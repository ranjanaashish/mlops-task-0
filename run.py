import argparse
import yaml
import pandas as pd
import numpy as np
import logging
import json
import time
import sys
from pathlib import Path

def error_exit(msg, version="v1", output_file="metrics.json"):
    logging.error(msg)
    err = {
        "version": version,
        "status": "error",
        "error_message": msg
    }
    with open(output_file, 'w') as f:
        json.dump(err, f, indent=2)
    print(json.dumps(err, indent=2))
    sys.exit(1)

def main():
    start_time = time.time()
    
    parser = argparse.ArgumentParser(description="MLOps Batch Job")
    parser.add_argument('--input', required=True, help='Input CSV file')
    parser.add_argument('--config', required=True, help='Config YAML file')
    parser.add_argument('--output', required=True, help='Output metric JSON file')
    parser.add_argument('--log-file', required=True, help='Output log file')
    
    args = parser.parse_args()
    
    logging.basicConfig(
        filename=args.log_file,
        filemode='w',
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=logging.INFO
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger('').addHandler(console)
    
    logging.info("Job started")
    
    version = "v1"
    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        error_exit(f"Failed to load config: {str(e)}", output_file=args.output)
        
    if not isinstance(config, dict):
        error_exit("Invalid config structure: not a dictionary", output_file=args.output)
        
    for req in ['seed', 'window', 'version']:
        if req not in config:
            error_exit(f"Invalid config structure: missing '{req}'", output_file=args.output)
            
    version = config['version']
    seed = config['seed']
    window = config['window']
    
    if not isinstance(seed, int) or not isinstance(window, int):
        error_exit("Invalid config structure: seed and window must be integers", version=version, output_file=args.output)
        
    logging.info(f"Config loaded + validated (seed: {seed}, window: {window}, version: {version})")
    
    np.random.seed(seed)
    
    if not Path(args.input).is_file():
        error_exit(f"Missing input file: {args.input}", version=version, output_file=args.output)
        
    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        error_exit(f"Invalid CSV format: {str(e)}", version=version, output_file=args.output)
        
    if df.empty:
        error_exit("Empty file", version=version, output_file=args.output)
        
    if 'close' not in df.columns:
        error_exit("Missing required column (close)", version=version, output_file=args.output)
        
    logging.info(f"Rows loaded: {len(df)}")
    
    logging.info(f"Computing rolling mean for window {window}")
    try:
        df['rolling_mean'] = df['close'].rolling(window=window).mean()
    except Exception as e:
        error_exit(f"Error computing rolling mean: {str(e)}", version=version, output_file=args.output)
        
    logging.info("Generating signal")
    try:
        df['signal'] = (df['close'] > df['rolling_mean']).astype(int)
    except Exception as e:
        error_exit(f"Error generating signal: {str(e)}", version=version, output_file=args.output)
        
    rows_processed = len(df)
    signal_rate = float(df['signal'].mean())
    runtime_ms = int((time.time() - start_time) * 1000)
    
    metrics = {
        "version": version,
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": round(signal_rate, 4),
        "latency_ms": runtime_ms,
        "seed": seed,
        "status": "success"
    }
    
    logging.info(f"Metrics summary: rows_processed={rows_processed}, signal_rate={metrics['value']}, latency_ms={runtime_ms}")
    
    try:
        with open(args.output, 'w') as f:
            json.dump(metrics, f, indent=2)
    except Exception as e:
        error_exit(f"Failed to write metrics: {str(e)}", version=version, output_file=args.output)
        
    logging.info("Job end: success")
    print(json.dumps(metrics, indent=2))
    
if __name__ == "__main__":
    main()
