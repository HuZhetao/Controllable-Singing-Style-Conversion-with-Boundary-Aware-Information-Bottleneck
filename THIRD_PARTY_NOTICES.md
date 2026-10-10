# Third-party notices

The repository's MIT license includes `Copyright (c) 2021 Jingyi Li`.
See [LICENSE](LICENSE) and the component-specific notices in the source files.

The conversion backbone belongs to the VITS/so-vits-svc family, with an
NSF-HiFiGAN-style decoder under `vdecoder/hifigan/`. Relevant project references:

- [VITS](https://github.com/jaywalnut310/vits)
- [so-vits-svc](https://github.com/svc-develop-team/so-vits-svc)
- [NSF-HiFiGAN](https://github.com/openvpi/nsf-hifigan)
- [OpenAI Whisper](https://github.com/openai/whisper), installed as a dependency.

`modules/campplus/` retains its 3D-Speaker copyright and Apache-2.0 file headers.
The Apache license text is supplied in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).
See [3D-Speaker](https://github.com/alibaba-damo-academy/3D-Speaker).

Optional helpers in `modules/F0Predictor/` and `hubert/` carry their own source
notices. The Whisper/Parselmouth workflow does not require these optional modules.

Weights and datasets are not included. Their own provider licenses apply when
downloaded separately. Dependency licenses remain those of their respective
projects.
