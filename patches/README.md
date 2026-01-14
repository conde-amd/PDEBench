# PDEBench Upstream Bug Patches

This directory contains patches to fix bugs in the upstream PDEBench repository
(`external/pdebench`). These patches are necessary for reproducibility on GPU.

## Quick Start

```bash
# Apply all patches
./patches/apply-patches.sh

# Check if patches can be applied (dry run)
./patches/apply-patches.sh --check

# Reverse/unapply patches
./patches/apply-patches.sh --reverse
```

## Patches

### unet-device-fix.patch

**Fixes two bugs in U-Net training:**

1. **Device mismatch in autoregressive training** (`train.py` line 239)
   - Bug: `pred = yy[..., :initial_step, :]` uses CPU tensor `yy`
   - Fix: `pred = yy_tensor[..., :initial_step, :]` uses GPU tensor
   - Error: `RuntimeError: Expected all tensors to be on the same device`

2. **Path concatenation bug** (`utils.py` line 184)
   - Bug: `root_path = Path(saved_folder + filename)` - string concat without separator
   - Fix: `root_path = (Path(saved_folder) / filename)` - proper path joining
   - Error: `FileNotFoundError` with malformed path like `/path/to/Train1D_file.hdf5`

### pinn-seed-fix.patch

**Fixes missing seed parameter in PINN 1D config:**

1. **Missing seed in config_pinn_pde1d.yaml**
   - Bug: Config file missing `seed` parameter required by training script
   - Fix: Add `seed: "0000"` to match other PINN configs
   - Error: `ConfigAttributeError: Key 'seed' is not in struct`

## Applying Patches in Container

The patches need to be applied inside the container where PDEBench runs:

```bash
# From host, copy patches to container
docker cp patches/ <container_id>:/workspace/

# Inside container
cd /workspace
./patches/apply-patches.sh
```

Or add to your container startup script.

## Notes

- These patches should be submitted upstream to PDEBench
- The FNO model works correctly without patches
