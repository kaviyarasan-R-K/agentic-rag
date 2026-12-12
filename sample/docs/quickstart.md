# Quickstart

## The three building blocks
Every Quillstream pipeline is made of a Source, one or more Transforms and a Sink. A Source produces records, a Transform changes or filters them, and a Sink writes them somewhere. Records move through the pipeline in batches.

## Writing your first pipeline
Create a file called pipeline.py. Import Pipeline, then chain the blocks: `Pipeline(name="demo").source(FileSource("input.jsonl")).transform(drop_nulls).sink(StdoutSink())`. The pipeline name is used for checkpoints and metrics, so keep it stable between runs.

## Running a pipeline
Start it with `quill run pipeline.py`. Quillstream reads the file, processes the records and exits when a finite source is exhausted. For a streaming source such as Kafka the process keeps running until you stop it.

## Dry runs
Add the `--dry-run` flag to process records without writing to the sink. A dry run still reads from the source and applies transforms, so it is a safe way to test a new transform against real data. Checkpoints are not advanced during a dry run.
