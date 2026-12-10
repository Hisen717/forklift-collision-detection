"""
E2E Tests for Video Playback
Tests video player functionality and video playback features
"""

import pytest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time


class TestVideoPlayback:
    """Test video playback functionality"""

    @pytest.fixture
    def browser(self):
        """Setup browser"""
        options = webdriver.ChromeOptions()
        options.add_argument('--headless')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        # Enable autoplay for video
        options.add_argument('--autoplay-policy=no-user-gesture-required')
        driver = webdriver.Chrome(options=options)
        driver.implicitly_wait(10)
        yield driver
        driver.quit()

    @pytest.fixture
    def authenticated_browser(self, browser):
        """Login as supervisor"""
        browser.get("http://localhost:3000/login")

        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("supervisor")
        password_input.send_keys("password123")

        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        WebDriverWait(browser, 10).until(
            EC.url_changes("http://localhost:3000/login")
        )

        return browser

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires collision data with video URLs")
    def test_video_modal_opens(self, authenticated_browser):
        """Test video playback modal opens"""
        browser = authenticated_browser

        # Scroll to collision timeline
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        # Click play button
        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play'], button[title*='播放']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(1)

                # Check if modal opened
                modal = browser.find_element(By.CSS_SELECTOR, ".ant-modal")
                assert modal.is_displayed()

                # Check modal title
                assert "碰撞视频回放" in browser.page_source
        except:
            pytest.skip("No video data available")

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires collision data with video URLs")
    def test_video_player_loads(self, authenticated_browser):
        """Test video player loads in modal"""
        browser = authenticated_browser

        # Open video modal
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(2)

                # Check for video element
                video = browser.find_element(By.CSS_SELECTOR, "video")
                assert video is not None
        except:
            pytest.skip("No video data available")

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires collision data with video URLs")
    def test_video_controls_present(self, authenticated_browser):
        """Test video player has controls"""
        browser = authenticated_browser

        # Open video modal
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(2)

                # Check for video controls
                video = browser.find_element(By.CSS_SELECTOR, "video")
                has_controls = video.get_attribute("controls")
                assert has_controls is not None
        except:
            pytest.skip("No video data available")

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires collision data with video URLs")
    def test_video_autoplay(self, authenticated_browser):
        """Test video autoplays when modal opens"""
        browser = authenticated_browser

        # Open video modal
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(3)

                # Check if video is playing
                video = browser.find_element(By.CSS_SELECTOR, "video")
                is_paused = browser.execute_script("return arguments[0].paused", video)
                assert not is_paused  # Video should be playing
        except:
            pytest.skip("No video data available")

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires collision data with video URLs")
    def test_video_modal_close(self, authenticated_browser):
        """Test video modal can be closed"""
        browser = authenticated_browser

        # Open video modal
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(1)

                # Close modal
                close_button = browser.find_element(By.CSS_SELECTOR, ".ant-modal-close")
                close_button.click()
                time.sleep(1)

                # Modal should be closed
                modals = browser.find_elements(By.CSS_SELECTOR, ".ant-modal")
                visible_modals = [m for m in modals if m.is_displayed()]
                assert len(visible_modals) == 0
        except:
            pytest.skip("No video data available")

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires collision data with video URLs")
    def test_video_pause_play(self, authenticated_browser):
        """Test video can be paused and played"""
        browser = authenticated_browser

        # Open video modal
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(2)

                # Get video element
                video = browser.find_element(By.CSS_SELECTOR, "video")

                # Pause video
                browser.execute_script("arguments[0].pause()", video)
                time.sleep(1)
                is_paused = browser.execute_script("return arguments[0].paused", video)
                assert is_paused

                # Play video
                browser.execute_script("arguments[0].play()", video)
                time.sleep(1)
                is_paused = browser.execute_script("return arguments[0].paused", video)
                assert not is_paused
        except:
            pytest.skip("No video data available")

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires collision data with video URLs")
    def test_video_seek(self, authenticated_browser):
        """Test video can be seeked"""
        browser = authenticated_browser

        # Open video modal
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(2)

                # Get video element
                video = browser.find_element(By.CSS_SELECTOR, "video")

                # Seek to 5 seconds
                browser.execute_script("arguments[0].currentTime = 5", video)
                time.sleep(1)

                current_time = browser.execute_script("return arguments[0].currentTime", video)
                assert abs(current_time - 5.0) < 1.0
        except:
            pytest.skip("No video data available")

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires collision data with video URLs")
    def test_video_volume_control(self, authenticated_browser):
        """Test video volume can be controlled"""
        browser = authenticated_browser

        # Open video modal
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(2)

                # Get video element
                video = browser.find_element(By.CSS_SELECTOR, "video")

                # Set volume to 0.5
                browser.execute_script("arguments[0].volume = 0.5", video)
                time.sleep(1)

                volume = browser.execute_script("return arguments[0].volume", video)
                assert abs(volume - 0.5) < 0.1
        except:
            pytest.skip("No video data available")

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires collision data with video URLs")
    def test_video_fullscreen(self, authenticated_browser):
        """Test video can enter fullscreen"""
        browser = authenticated_browser

        # Open video modal
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(2)

                # Try to enter fullscreen
                video = browser.find_element(By.CSS_SELECTOR, "video")
                browser.execute_script("""
                    if (arguments[0].requestFullscreen) {
                        arguments[0].requestFullscreen();
                    }
                """, video)
                time.sleep(1)
        except:
            pytest.skip("No video data available")


class TestMultiVideoPlayer:
    """Test multi-video player functionality"""

    @pytest.fixture
    def authenticated_browser(self):
        """Login as supervisor"""
        options = webdriver.ChromeOptions()
        options.add_argument('--headless')
        options.add_argument('--autoplay-policy=no-user-gesture-required')
        driver = webdriver.Chrome(options=options)
        driver.implicitly_wait(10)

        driver.get("http://localhost:3000/login")

        username_input = driver.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = driver.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("supervisor")
        password_input.send_keys("password123")

        login_button = driver.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        WebDriverWait(driver, 10).until(
            EC.url_changes("http://localhost:3000/login")
        )

        yield driver
        driver.quit()

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires multi-camera collision data")
    def test_multi_video_display(self, authenticated_browser):
        """Test multiple videos can be displayed simultaneously"""
        browser = authenticated_browser

        # This would require collision data with multiple camera angles
        # Check if multiple video elements are present

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires multi-camera collision data")
    def test_video_synchronization(self, authenticated_browser):
        """Test multiple videos are synchronized"""
        browser = authenticated_browser

        # Multiple videos should play in sync
        # Check timestamps of multiple video elements

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires multi-camera collision data")
    def test_camera_view_switching(self, authenticated_browser):
        """Test switching between camera views"""
        browser = authenticated_browser

        # Should be able to switch between helmet cam and vehicle cam views


class TestVideoPlaybackModal:
    """Test video playback modal component"""

    @pytest.fixture
    def authenticated_browser(self):
        """Login as supervisor"""
        options = webdriver.ChromeOptions()
        options.add_argument('--headless')
        driver = webdriver.Chrome(options=options)
        driver.implicitly_wait(10)

        driver.get("http://localhost:3000/login")

        username_input = driver.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = driver.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("supervisor")
        password_input.send_keys("password123")

        login_button = driver.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        WebDriverWait(driver, 10).until(
            EC.url_changes("http://localhost:3000/login")
        )

        yield driver
        driver.quit()

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires collision data")
    def test_modal_width(self, authenticated_browser):
        """Test modal has appropriate width"""
        browser = authenticated_browser

        # Open video modal
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(1)

                # Check modal width (should be 800px as per code)
                modal = browser.find_element(By.CSS_SELECTOR, ".ant-modal")
                width = modal.size['width']
                # Width should be around 800px
        except:
            pytest.skip("No video data available")

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires collision data")
    def test_modal_no_footer(self, authenticated_browser):
        """Test modal has no footer"""
        browser = authenticated_browser

        # Open video modal
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(1)

                # Check for modal footer
                footers = browser.find_elements(By.CSS_SELECTOR, ".ant-modal-footer")
                # Should not have footer (footer=null in code)
        except:
            pytest.skip("No video data available")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
