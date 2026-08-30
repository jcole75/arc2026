# Colab replay: support-grounded role binding

The portable replay consists of:

- [notebook on Google Drive](https://drive.google.com/file/d/1Rnq6ws0dbFIxGHrY2WIo9cNZhL3ld1oL/view?usp=drivesdk)
- [bundle on Google Drive](https://drive.google.com/file/d/1z9GtnkkM04BiOGiWTq98LuxLgD1a6qtj/view?usp=drivesdk)
- [SHA-256 record on Google Drive](https://drive.google.com/file/d/1uq4VaCC1Xiwvu8hkvmaz0n_OWhwUtkbs/view?usp=drivesdk)

Open the notebook with Google Colab, select a GPU runtime, and upload the ZIP
and `.sha256` files when prompted. The notebook verifies
`6396a4a41070e542de6fb299388619df1b3937da5db115c48aa52f63f3893679`
before extraction, runs the relevant tests, and replays the frozen 2,000-step,
three-seed role-recovery program.

The bundle contains the recorded terminal-transfer ledgers but omits its large
DRM checkpoints and optimizer states. The terminal result is therefore
inspectable in Colab but is not automatically retrained there.
