# Deviations from PROTOCOL.md
Write every change, failure, skipped run or reinterpretation here, with the date and why. Empty means nothing deviated.

- 2026-12-18: The training code was written and smoke-tested on synthetic data in a sandbox with no GPU and no access to the dataset host. No real training result existed when the protocol was fixed. Hardware (Yosys) results were produced before the training protocol amendments (items 12 to 18) were written down.
- 2026-12-18: First dataset download from download.tensorflow.org failed on Colab with an SSL certificate hostname mismatch. Verification was NOT disabled. The same official file was fetched from https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz instead (URL line in kws_qat.py changed; nothing else). The dataset split sizes were train 36,923, validation 4,443, test 4,888 clips.
- 2026-12-18: Training was run by Claude through Cal's Colab account (T4 GPU) at Cal's request. The 12-run sweep and its settings are exactly those in PROTOCOL.md items 1 to 18. [Cal: confirm nothing else changed before submitting.]
