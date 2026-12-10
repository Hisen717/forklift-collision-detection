# Testing & Simulation Environment

Complete testing and simulation infrastructure for the Forklift Collision Detection System.

## Directory Structure

```
tests/
├── unit/              # Unit tests
├── integration/       # Integration tests
├── e2e/              # End-to-end tests
├── load/             # Load/stress tests
├── conftest.py       # Shared pytest fixtures
├── pytest.ini        # Pytest configuration
└── requirements.txt  # Testing dependencies

simulation/
├── scenarios/        # Collision scenario definitions
├── data-generator/   # Synthetic data generation
└── output/          # Generated test data
```

## Setup

### Install Dependencies

```bash
# Install testing dependencies
pip install -r tests/requirements.txt

# Install Playwright browsers (for E2E tests)
playwright install
```

### Environment Setup

```bash
# Copy environment template
cp .env.example .env

# Start required services
docker-compose up -d
```

## Running Tests

### Unit Tests

```bash
# Run all unit tests
pytest tests/unit -v

# Run with coverage
pytest tests/unit --cov=backend --cov-report=html

# Run specific test file
pytest tests/unit/test_detection.py -v
```

### Integration Tests

```bash
# Run all integration tests
pytest tests/integration -v

# Run API tests only
pytest tests/integration/test_api.py -v
```

### End-to-End Tests

```bash
# Ensure services are running
docker-compose up -d

# Run E2E tests
pytest tests/e2e -v

# Run with browser visible (for debugging)
pytest tests/e2e --headed
```

### Load Tests

```bash
# Start Locust
cd tests/load
locust -f locustfile.py --host=http://localhost:8000

# Access web UI at http://localhost:8089

# Run headless
locust -f locustfile.py --host=http://localhost:8000 \
  --users 100 --spawn-rate 10 --run-time 5m --headless
```

## Simulation Environment

### Generate Synthetic Data

```bash
cd simulation/data-generator
python generator.py
```

This generates:
- Synthetic images for various collision scenarios
- Annotations in COCO format
- Metadata for training and testing

### Collision Scenarios

Predefined scenarios in `simulation/scenarios/collision_scenarios.py`:

1. **head_on_collision** - High risk, direct collision path
2. **blind_corner** - High risk, limited visibility
3. **crossing_path** - Medium risk, perpendicular paths
4. **rear_approach** - Medium risk, same direction
5. **safe_distance** - Low risk, adequate separation

### Customize Scenarios

```python
from simulation.scenarios.collision_scenarios import SCENARIOS
from simulation.data_generator.generator import SyntheticDataGenerator

# Add custom scenario
SCENARIOS["custom_scenario"] = {
    "description": "Your scenario description",
    "objects": [...],
    "risk_level": "high"
}

# Generate data
generator = SyntheticDataGenerator()
generator.generate_dataset(SCENARIOS)
```

## CI/CD Pipeline

GitHub Actions workflow (`.github/workflows/ci.yml`) runs:

1. **Unit Tests** - Python 3.9, 3.10, 3.11
2. **Integration Tests** - API and database tests
3. **Frontend Tests** - Jest and linting
4. **E2E Tests** - Full system tests
5. **Security Scan** - Trivy vulnerability scanning
6. **Build & Push** - Docker images (on main branch)

### Required Secrets

Configure in GitHub repository settings:

- `DOCKER_USERNAME` - Docker Hub username
- `DOCKER_PASSWORD` - Docker Hub password

## Test Coverage

View coverage reports:

```bash
# Generate HTML report
pytest --cov=backend --cov-report=html

# Open in browser
open htmlcov/index.html
```

Target coverage: 80%+ for critical modules

## Best Practices

1. **Write tests first** - TDD approach for new features
2. **Keep tests isolated** - No dependencies between tests
3. **Use fixtures** - Reuse common setup code
4. **Mock external services** - Don't rely on external APIs
5. **Test edge cases** - Not just happy paths
6. **Keep tests fast** - Unit tests < 1s, integration < 10s

## Troubleshooting

### Tests Failing Locally

```bash
# Clean up test artifacts
rm -rf .pytest_cache __pycache__

# Rebuild containers
docker-compose down -v
docker-compose up -d --build
```

### Selenium/Playwright Issues

```bash
# Update browser drivers
playwright install --force

# Check browser versions
playwright --version
```

### Load Test Connection Errors

```bash
# Verify backend is running
curl http://localhost:8000/health

# Check logs
docker-compose logs backend
```

## Contributing

When adding new features:

1. Write unit tests for new functions/classes
2. Add integration tests for API endpoints
3. Update E2E tests if UI changes
4. Run full test suite before committing
5. Ensure coverage doesn't decrease

## Resources

- [Pytest Documentation](https://docs.pytest.org/)
- [Locust Documentation](https://docs.locust.io/)
- [Selenium Documentation](https://www.selenium.dev/documentation/)
- [Playwright Documentation](https://playwright.dev/)
