"""VITS/NSF-HiFiGAN training with synchronized multi-GPU data sampling."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", default="configs/config.json")
    parser.add_argument("-m", "--model", required=True, help="Run name under logs/")
    parser.add_argument("--resume", action="store_true", help="Resume a matching G/D pair at the next epoch")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--max-steps", type=int, help="Stop after this total number of optimizer steps")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    import torch
    import torch.multiprocessing as mp
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; install a CUDA build of PyTorch. CPU is supported for smoke checks.")
    world_size = torch.cuda.device_count() if args.device == "cuda" else 1
    if world_size > 1:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", str(cfg["train"]["port"]))
        mp.spawn(run, nprocs=world_size, args=(world_size, args))
    else:
        run(0, world_size, args)


def run(rank, world_size, args):
    import random
    import numpy as np
    import torch
    from torch.nn import functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, DistributedSampler
    from torch.utils.tensorboard import SummaryWriter
    import torch.distributed as dist
    import utils
    from data_utils import TextAudioSpeakerLoader, TextAudioCollate
    from models import SynthesizerTrn, MultiPeriodDiscriminator
    from modules import commons
    from modules.losses import discriminator_loss, generator_loss, feature_loss, kl_loss
    from modules.mel_processing import spec_to_mel_torch, mel_spectrogram_torch

    hps = utils.get_hparams_from_file(args.config)
    device = torch.device(f"cuda:{rank}" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("gloo" if os.name == "nt" else "nccl", rank=rank, world_size=world_size)
    random.seed(hps.train.seed + rank)
    np.random.seed(hps.train.seed + rank)
    torch.manual_seed(hps.train.seed)
    dataset = TextAudioSpeakerLoader(hps.data.training_files, hps)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    loader = DataLoader(dataset, batch_size=hps.train.batch_size, shuffle=sampler is None, sampler=sampler,
                        num_workers=getattr(hps.train, "num_workers", 0), collate_fn=TextAudioCollate())
    val_loader = None
    if rank == 0 and hps.train.eval_interval > 0:
        val_loader = DataLoader(TextAudioSpeakerLoader(hps.data.validation_files, hps), batch_size=1, collate_fn=TextAudioCollate())
    generator = SynthesizerTrn(hps.data.filter_length // 2 + 1, hps.train.segment_size // hps.data.hop_length,
                              sampling_rate=hps.data.sampling_rate, **hps.model).to(device)
    discriminator = MultiPeriodDiscriminator(hps.model.use_spectral_norm).to(device)
    opt_g = torch.optim.AdamW(generator.parameters(), lr=hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)
    opt_d = torch.optim.AdamW(discriminator.parameters(), lr=hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)
    model_dir = Path("logs") / args.model
    model_dir.mkdir(parents=True, exist_ok=True)
    start_epoch, step = 1, 0
    if args.resume:
        candidates = sorted(model_dir.glob("G_*.pth"), key=lambda p: int(p.stem[2:]))
        if not candidates:
            raise FileNotFoundError(f"No generator checkpoint in {model_dir}")
        g_path = candidates[-1]
        d_path = model_dir / ("D_" + g_path.name[2:])
        g_state = torch.load(g_path, map_location="cpu", weights_only=True)
        d_state = torch.load(d_path, map_location="cpu", weights_only=True)
        for module, optimizer, state in ((generator, opt_g, g_state), (discriminator, opt_d, d_state)):
            module.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
        if g_state["iteration"] != d_state["iteration"]:
            raise ValueError("Generator and discriminator checkpoints have different epochs")
        start_epoch, step = g_state["iteration"] + 1, g_state["global_step"]
    elif any(model_dir.glob("G_*.pth")):
        raise FileExistsError(f"{model_dir} already has checkpoints; use --resume or a different run name")
    sched_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, hps.train.lr_decay)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, hps.train.lr_decay)
    if args.resume:
        sched_g.load_state_dict(g_state["scheduler"])
        sched_d.load_state_dict(d_state["scheduler"])
    amp = bool(hps.train.fp16_run and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if args.resume and "scaler" in g_state:
        scaler.load_state_dict(g_state["scaler"])
    if world_size > 1:
        generator = DDP(generator, device_ids=[rank], find_unused_parameters=True)
        discriminator = DDP(discriminator, device_ids=[rank])
    writer = SummaryWriter(str(model_dir)) if rank == 0 else None
    if rank == 0:
        (model_dir / "config.json").write_text(Path(args.config).read_text(encoding="utf-8"), encoding="utf-8")
    try:
        for epoch in range(start_epoch, hps.train.epochs + 1):
            if args.max_steps is not None and step >= args.max_steps:
                break
            if sampler is not None:
                sampler.set_epoch(epoch)
            generator.train()
            discriminator.train()
            for batch in loader:
                f0, spec, wav, singer, uv, features, note, ph, tech, lengths = [x.to(device) for x in batch[:10]]
                with torch.autocast(device_type=device.type, enabled=amp):
                    mel = spec_to_mel_torch(spec, hps.data.filter_length, hps.data.n_mel_channels, hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax)
                    generated, ids, mask, latent, pred_f0, _, target_f0 = generator(features, f0, uv, spec, note, ph, tech, g=singer, c_lengths=lengths, spec_lengths=lengths)
                    _, z_p, _, logs_q, m_p, logs_p = latent
                    target_mel = commons.slice_segments(mel, ids, hps.train.segment_size // hps.data.hop_length)
                    generated_mel = mel_spectrogram_torch(generated.squeeze(1), hps.data.filter_length, hps.data.n_mel_channels, hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length, hps.data.mel_fmin, hps.data.mel_fmax)
                    target_wav = commons.slice_segments(wav, ids * hps.data.hop_length, hps.train.segment_size)
                    real, fake, _, _ = discriminator(target_wav, generated.detach())
                    loss_d, _, _ = discriminator_loss(real, fake)
                opt_d.zero_grad(set_to_none=True)
                scaler.scale(loss_d).backward()
                scaler.step(opt_d)
                with torch.autocast(device_type=device.type, enabled=amp):
                    real, fake, real_features, fake_features = discriminator(target_wav, generated)
                    loss_g, _ = generator_loss(fake)
                    loss_mel = F.l1_loss(target_mel.float(), generated_mel.float()) * hps.train.c_mel
                    loss_kl = kl_loss(z_p.float(), logs_q.float(), m_p.float(), logs_p.float(), mask.float()) * hps.train.c_kl
                    loss_pitch = ((pred_f0.float() - target_f0.float()).square() * mask).sum() / mask.sum().clamp_min(1)
                    total_g = loss_g + feature_loss(real_features, fake_features) + loss_mel + loss_kl + loss_pitch
                if not torch.isfinite(total_g) or not torch.isfinite(loss_d):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                opt_g.zero_grad(set_to_none=True)
                scaler.scale(total_g).backward()
                scaler.step(opt_g)
                scaler.update()
                step += 1
                if rank == 0 and (step == 1 or step % hps.train.log_interval == 0):
                    print(f"Epoch {epoch}, step {step}, G={total_g.item():.4f}, D={loss_d.item():.4f}", flush=True)
                    writer.add_scalar("loss/g", total_g.item(), step)
                    writer.add_scalar("loss/d", loss_d.item(), step)
                if hps.train.eval_interval > 0 and step % hps.train.eval_interval == 0:
                    if world_size > 1:
                        dist.barrier()
                    if rank == 0:
                        evaluate(hps, generator.module if hasattr(generator, "module") else generator, val_loader, writer, step, device)
                    if world_size > 1:
                        dist.barrier()
                if args.max_steps is not None and step >= args.max_steps:
                    break
            sched_g.step()
            sched_d.step()
            if rank == 0:
                for prefix, module, optimizer, scheduler in (("G", generator, opt_g, sched_g), ("D", discriminator, opt_d, sched_d)):
                    state = module.module.state_dict() if hasattr(module, "module") else module.state_dict()
                    torch.save(dict(model=state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), iteration=epoch, global_step=step, learning_rate=opt_g.param_groups[0]["lr"]), model_dir / f"{prefix}_{step}.pth")
                if hps.train.keep_ckpts > 0:
                    checkpoints = sorted(model_dir.glob("G_*.pth"), key=lambda p: int(p.stem[2:]))
                    for old in checkpoints[:-hps.train.keep_ckpts]:
                        old.unlink()
                        old.with_name("D_" + old.name[2:]).unlink(missing_ok=True)
            if world_size > 1:
                dist.barrier()
    finally:
        if writer is not None:
            writer.close()
        if world_size > 1:
            dist.destroy_process_group()


def evaluate(hps, model, loader, writer, step, device):
    import torch
    model.eval()
    with torch.inference_mode():
        sample = next(iter(loader))
        f0, _, wav, singer, uv, features, note, ph, tech = [x.to(device) for x in sample[:9]]
        audio = model.infer(features, f0, uv, note, ph, tech, g=singer)[0]
        writer.add_audio("eval/generated", audio.cpu(), step, hps.data.sampling_rate)
        writer.add_audio("eval/reference", wav[0].cpu(), step, hps.data.sampling_rate)
    model.train()


if __name__ == "__main__":
    main()
