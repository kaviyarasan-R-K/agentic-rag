# Configuration

## The configuration file
Quillstream reads settings from a file named quill.toml in the working directory. Use the `--config` flag to point at a different file. The file is optional; every setting has a default.

## Environment variables
Any setting can be overridden with an environment variable that starts with QUILL_ followed by the setting name in capitals, for example QUILL_BATCH_SIZE. Use environment variables for secrets such as API tokens so they never end up in the file.

## Precedence rules
When the same setting is defined in several places the order of precedence is: command line flags first, then environment variables, then quill.toml, then built-in defaults.

## Common settings
batch_size controls how many records are processed together and defaults to 500. flush_interval is the maximum time in seconds a partial batch waits before being written and defaults to 5. worker_count sets the number of parallel workers and defaults to 4. checkpoint_dir is where progress is saved and defaults to .quill/checkpoints.
