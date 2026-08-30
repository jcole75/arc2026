# Colab replay: support-grounded spatial recovery

- [Notebook on Google Drive](https://drive.google.com/file/d/1VkAvmn4gaur48eveZd5CBpeV0ZLrjDTK/view?usp=drivesdk)
- [Portable bundle on Google Drive](https://drive.google.com/file/d/1ANwLSMENKWaZCSigb5E-nZ8DbiwJbRTM/view?usp=drivesdk)
- [SHA-256 record on Google Drive](https://drive.google.com/file/d/19ay5t0SKO3nC2z02jFUXZKObaTYLaQA7/view?usp=drivesdk)

Open the notebook with Google Colab, select a GPU runtime, and upload the ZIP
and checksum when prompted. The notebook verifies
`16f63489ee2510e2a4975c290c27718dbaea983cf69ea5d9cc5c1c1024859b9c`,
runs the relevant tests, and replays the immutable 1,000-step three-seed
spatial-recovery screen.

The expected scientific outcome is the registered 0/3 recovery failure. No
terminal selective-operation or reinforcement-learning stage is included
because the recovery stop occurred first.
