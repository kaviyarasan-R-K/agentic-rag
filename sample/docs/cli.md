# Command Line Reference

## quill run
Runs a pipeline file. Useful flags are --dry-run, --config to choose a configuration file, and --workers to override worker_count for one run.

## quill validate
Checks a pipeline file for mistakes without reading any data. It verifies that all blocks are connected and that the schema of each stage matches the next.

## quill doctor
Diagnoses the installation, configuration and connectivity. Exit code 0 means every check passed.

## quill replay-dlq
Reads the dead-letter file and sends the records through the pipeline again. Use --limit to replay only the first N records and --dlq-path to choose a different file.

## quill migrate-checkpoints
Upgrades checkpoint files after a major version upgrade. It keeps a backup copy of each file with the suffix .bak.

## quill version
Prints the installed Quillstream version.
