# Load Testing Configuration

## Running Load Tests

### Install Locust
```bash
pip install locust
```

### Run Load Test
```bash
cd tests/load
locust -f locustfile.py --host=http://localhost:8000
```

### Access Web UI
Open browser: http://localhost:8089

## Test Scenarios

### 1. Normal Load
- Users: 10-50
- Spawn rate: 5/sec
- Duration: 5 minutes

### 2. Peak Load
- Users: 100-200
- Spawn rate: 10/sec
- Duration: 10 minutes

### 3. Stress Test
- Users: 500+
- Spawn rate: 20/sec
- Duration: 15 minutes

## Metrics to Monitor
- Response time (p50, p95, p99)
- Requests per second
- Failure rate
- CPU/Memory usage
- GPU utilization (if applicable)
