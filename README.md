# MLOps Task
Batch job for processing OHLCV data.

## Local Execution
```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker Execution
```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

## Outputs
- `metrics.json`: JSON file with execution metrics.
- `run.log`: Execution logs.
