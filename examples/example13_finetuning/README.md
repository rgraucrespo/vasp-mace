# Example 13: fine-tuning MACE on VASP calculations

Input files for fine-tuning MACE-MPA-0 on your own VASP OUTCARs. **This
example ships no OUTCARs**: point `ML_OUTCARS` at your own VASP runs. The full
guide is [FINETUNING.md](../../FINETUNING.md).

| File | Purpose |
|------|---------|
| `INCAR` | `ML_FINETUNE = .TRUE.`, the starting model, the production dispersion (`IVDW`), and the optional `ML_FT_*` tags with their defaults |
| `ML_OUTCARS` | Template list of OUTCARs with per-file options: edit the paths |
| `settings_extra.yaml` | A small `ML_FT_SETTINGS` file for options without an INCAR tag |
| `settings_reference.yaml` | Every setting with its default value (reference) |

## Steps

1. Copy this directory and name it after your model (the default model name is
   the directory name):

   ```bash
   cp -r example13_finetuning ~/work/my_ft && cd ~/work/my_ft
   ```

2. Edit `ML_OUTCARS` so it lists your OUTCARs. All of them should come from one
   DFT setup (functional, PAW potentials, `ENCUT`, smearing). Mark one or two
   that represent your production use `split=test`.

3. Set `IVDW` in `INCAR` to the dispersion correction you will use in
   production (`0` for none). It is subtracted from the labels and added back
   automatically when the model is used.

4. Check the data and settings without training:

   ```bash
   vasp-mace --dry-run
   ```

   Read the `[note]`/`[warn]` lines (split, dispersion), `data/meta.json` and
   `train_command.sh`.

5. Train on a GPU machine (`pip install "vasp-mace[tuna]"`; the first run
   downloads the replay data, so it needs internet):

   ```bash
   vasp-mace
   ```

6. Check `evaluation.txt` and `plots/parity_test.png`: the fine-tuned errors on
   the test set should be clearly below the foundation model's.

7. Use the model:

   ```
   ML_MODEL = ~/work/my_ft/my_ft_finetuned.model
   ```
