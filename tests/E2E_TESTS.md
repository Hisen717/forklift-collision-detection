# Frontend E2E Testing Guide

End-to-end testing suite for the forklift collision detection frontend application.

## Test Coverage

### 1. Login Flow (`test_login.py`)
- ✅ Login page loads correctly
- ✅ Successful login with valid credentials
- ✅ Login fails with invalid credentials
- ✅ Form validation (empty fields, missing username/password)
- ✅ Login button loading state
- ✅ Keyboard submit (Enter key)
- ✅ Password masking
- ✅ Role-based redirects (supervisor vs driver)

### 2. Supervisor Dashboard (`test_supervisor_dashboard.py`)
- ✅ Dashboard loads correctly
- ✅ Statistics cards display (online forklifts, collisions, system status)
- ✅ Real-time alerts section
- ✅ Collision trend chart (7-day)
- ✅ Severity distribution chart (pie chart)
- ✅ Fleet management table
- ✅ Collision timeline
- ✅ Video playback modal
- ✅ Logout functionality
- ✅ Responsive layout
- ✅ Chart interactions
- ✅ Fleet table sorting/filtering

### 3. Driver Dashboard (`test_driver_dashboard.py`)
- ✅ Dashboard loads correctly
- ✅ Safety statistics (score, safe days, collisions, ranking)
- ✅ Safety score gauge
- ✅ Behavior trend chart
- ✅ Behavior analysis chart
- ✅ Collision timeline
- ✅ Improvement suggestions
- ✅ Video playback modal
- ✅ Logout functionality
- ✅ Responsive layout
- ✅ Weekly trend data

### 4. WebSocket Real-time Updates (`test_realtime_updates.py`)
- ⚠️ WebSocket connection establishment
- ⚠️ Real-time collision alerts
- ⚠️ Forklift status updates
- ⚠️ Collision count updates
- ⚠️ Alert notifications
- ⚠️ Alert auto-dismiss
- ⚠️ Multiple alerts queue (max 10)
- ⚠️ WebSocket reconnection
- ⚠️ Timeline updates
- ✅ WebSocket cleanup on logout

*Note: ⚠️ tests require running WebSocket server and mock events*

### 5. Video Playback (`test_video_playback.py`)
- ⚠️ Video modal opens
- ⚠️ Video player loads
- ⚠️ Video controls present
- ⚠️ Video autoplay
- ⚠️ Modal close
- ⚠️ Pause/play functionality
- ⚠️ Video seeking
- ⚠️ Volume control
- ⚠️ Fullscreen mode
- ⚠️ Multi-video display
- ⚠️ Video synchronization
- ⚠️ Camera view switching

*Note: ⚠️ tests require collision data with video URLs*

## Setup

### Prerequisites

```bash
# Install Selenium and WebDriver
pip install selenium

# Install Chrome WebDriver
# Download from: https://chromedriver.chromium.org/
# Or use webdriver-manager:
pip install webdriver-manager
```

### Frontend Setup

```bash
# Start frontend development server
cd frontend
npm install
npm run dev
```

Frontend should be running at `http://localhost:3000`

### Backend Setup

```bash
# Start backend API server
cd backend
python -m uvicorn main:app --reload
```

Backend should be running at `http://localhost:8000`

## Running Tests

### All E2E Tests

```bash
# Run all E2E tests
pytest tests/e2e -v

# Run with visible browser (non-headless)
pytest tests/e2e -v --headed
```

### Individual Test Files

```bash
# Login tests
pytest tests/e2e/test_login.py -v

# Supervisor dashboard tests
pytest tests/e2e/test_supervisor_dashboard.py -v

# Driver dashboard tests
pytest tests/e2e/test_driver_dashboard.py -v

# Real-time updates tests
pytest tests/e2e/test_realtime_updates.py -v

# Video playback tests
pytest tests/e2e/test_video_playback.py -v
```

### Specific Test Cases

```bash
# Run specific test class
pytest tests/e2e/test_login.py::TestLogin -v

# Run specific test method
pytest tests/e2e/test_login.py::TestLogin::test_login_with_valid_credentials -v

# Run tests matching pattern
pytest tests/e2e -k "dashboard" -v
```

### Skip Marked Tests

```bash
# Skip tests that require WebSocket server
pytest tests/e2e -v -m "not skip"

# Run only non-skipped tests
pytest tests/e2e -v --ignore-markers
```

## Test Configuration

### Browser Options

Tests use Chrome in headless mode by default. To run with visible browser:

```python
# In test file, modify browser fixture:
options = webdriver.ChromeOptions()
# options.add_argument('--headless')  # Comment this out
```

### Base URL Configuration

Default base URL is `http://localhost:3000`. To change:

```python
@pytest.fixture
def base_url(self):
    return "http://your-frontend-url:port"
```

### Test Credentials

Default test credentials:
- Supervisor: `supervisor` / `password123`
- Driver: `driver001` / `password123`

Update in backend or modify test files if different.

## Test Data Requirements

### For Full Test Coverage

1. **User Accounts**
   - Supervisor account
   - Driver account(s)

2. **Collision Data**
   - Recent collisions (last 7 days)
   - Collisions with different severity levels
   - Collisions with video URLs

3. **Forklift Data**
   - Multiple forklifts
   - Different statuses (online, offline, warning)
   - Real-time status updates

4. **WebSocket Server**
   - Running WebSocket server
   - Ability to send mock events:
     - `collision_detected`
     - `forklift_status_update`

## Troubleshooting

### ChromeDriver Issues

```bash
# Install webdriver-manager for automatic driver management
pip install webdriver-manager

# Update test to use webdriver-manager:
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service

service = Service(ChromeDriverManager().install())
driver = webdriver.Chrome(service=service, options=options)
```

### Frontend Not Running

```bash
# Check if frontend is accessible
curl http://localhost:3000

# Start frontend if not running
cd frontend && npm run dev
```

### Backend Not Running

```bash
# Check if backend is accessible
curl http://localhost:8000/health

# Start backend if not running
cd backend && uvicorn main:app --reload
```

### Element Not Found Errors

- Increase implicit wait time
- Add explicit waits for dynamic content
- Check if selectors match actual HTML

```python
# Increase implicit wait
driver.implicitly_wait(20)

# Add explicit wait
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

element = WebDriverWait(driver, 10).until(
    EC.presence_of_element_located((By.ID, "element-id"))
)
```

### Timeout Errors

- Increase wait times
- Check network connectivity
- Verify services are running

### Video Tests Failing

- Ensure collision data includes video URLs
- Check video files are accessible
- Verify video format is supported

## CI/CD Integration

### GitHub Actions

```yaml
name: E2E Tests

on: [push, pull_request]

jobs:
  e2e-tests:
    runs-on: ubuntu-latest

    steps:
    - uses: actions/checkout@v3

    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.10'

    - name: Set up Node.js
      uses: actions/setup-node@v3
      with:
        node-version: '18'

    - name: Install dependencies
      run: |
        pip install -r tests/requirements.txt
        cd frontend && npm ci

    - name: Start services
      run: |
        docker-compose up -d
        sleep 10

    - name: Run E2E tests
      run: |
        pytest tests/e2e -v --html=report.html

    - name: Upload test report
      uses: actions/upload-artifact@v3
      with:
        name: e2e-test-report
        path: report.html
```

## Best Practices

1. **Use Page Object Pattern**: Create page objects for reusable components
2. **Explicit Waits**: Use explicit waits instead of sleep()
3. **Unique Selectors**: Use data-testid attributes for stable selectors
4. **Clean Up**: Always close browser in fixtures
5. **Independent Tests**: Each test should be independent
6. **Mock Data**: Use mock data for consistent testing
7. **Screenshots**: Capture screenshots on failure

## Adding New Tests

### Test Structure

```python
import pytest
from selenium import webdriver
from selenium.webdriver.common.by import By

class TestNewFeature:
    """Test new feature"""

    @pytest.fixture
    def browser(self):
        """Setup browser"""
        options = webdriver.ChromeOptions()
        options.add_argument('--headless')
        driver = webdriver.Chrome(options=options)
        yield driver
        driver.quit()

    @pytest.mark.e2e
    def test_feature_works(self, browser):
        """Test feature functionality"""
        browser.get("http://localhost:3000")
        # Test implementation
        assert True
```

### Naming Conventions

- Test files: `test_*.py`
- Test classes: `Test*`
- Test methods: `test_*`
- Use descriptive names

## Performance Considerations

- E2E tests are slow (browser startup, page loads)
- Run in parallel when possible
- Use headless mode for CI/CD
- Cache browser binaries
- Minimize test data setup

## Contact

For E2E testing questions:
- Test Engineer: test-engineer
- Frontend Developer: frontend-developer
- Team Lead: team-lead
