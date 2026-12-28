# Kept Frames and Cache Limits

Inspect, clear, and cap the showing and full playback frames kept in memory and on disk by `rendom play`.

## Example

```sh
rendom cache show
rendom cache limit
```

```json expect
{"ok": true, "command": "cache limit", "data": {"disk_limit_bytes": 1, "memory_limit_bytes": 1}}
```

## Five values

- `rendom cache show [--scene FILE] [--older DAYS]`: counts kept playback frames and previews on disk.
- `rendom cache clear [--scene FILE] [--older DAYS]`: removes matching kept frames and previews from disk.
- `rendom cache limit [--disk GB] [--memory GB] [--path DIR]`: reads or saves cache limits and folder for the next launch.
- Showing vs full forms: Fit plays compact 8-bit showing forms; standing still or 1:1 swaps in exact full forms without a jump.
- Environment overrides: `RENDOM_FRAME_CACHE_DIR`, `RENDOM_FRAME_CACHE_MEMORY_BYTES`, and `RENDOM_FRAME_CACHE_DISK_BYTES` override saved limits.

Memory defaults to one quarter of physical RAM and evicts distant full forms before showing forms. Disk defaults to 20 GB in the user's settings folder (stopping below 40 GB free); move it to a roomier drive with an absolute `--path`. `rendom play state` reports card, memory, disk, and preview levels; saves dim stale frames, undo reuses matching ones, and `rendom render final` PNG16 files can populate the film-view cache. More: `rendom guide play`, `rendom help cache`.

## Picture

Run `rendom guide cache --picture` to write `cache.png` from the example above (kept-frame cache limits and disk usage card).

## Usual mistake

- Passing a relative directory to `rendom cache limit --path` (`cli.usage`): pass an absolute path on a drive with free space.
