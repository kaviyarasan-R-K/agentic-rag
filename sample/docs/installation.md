# Installing Quillstream

## Requirements
Quillstream needs Python 3.10 or newer and runs on Linux and macOS. Windows support is experimental. You also need about 200 MB of free disk space for the package and its dependencies. A virtual environment is strongly recommended so that Quillstream's dependencies do not clash with other projects.

## Installing with pip
Create a virtual environment and run `pip install quillstream`. The base package includes the core engine and the command line tool. Optional connectors are installed as extras: `pip install "quillstream[kafka]"` adds the Kafka connector and `pip install "quillstream[s3]"` adds the S3 connector. You can combine extras with a comma.

## Verifying the installation
Run `quill version` to print the installed version. Then run `quill doctor`, which checks the Python version, the configuration file and network access to your sinks. A healthy install prints "all checks passed".

## Upgrading and uninstalling
Upgrade with `pip install --upgrade quillstream`. Checkpoints written by an older minor version stay readable, but a major version upgrade may require running `quill migrate-checkpoints` first. Remove the package with `pip uninstall quillstream`; this does not delete your checkpoint directory.
