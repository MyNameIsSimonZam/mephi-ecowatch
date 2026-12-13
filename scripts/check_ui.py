"""Проверка интерфейса в Chromium с настоящим HTTP API.

Запуск: python scripts/check_ui.py. Нужен Playwright и установленный Chromium.
Модели здесь не запускаются: загрузку весов проверяет отдельный workflow.
"""

import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests-artifacts"
BASE = "http://127.0.0.1:8765"


def wait_for_server(process):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Сервер завершился до запуска браузера.")
        try:
            with urlopen(BASE, timeout=1) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            time.sleep(0.1)
    raise TimeoutError("Сервер не запустился за 15 секунд.")


def metric(page, index, value):
    expect(page.locator("#metrics .metric b").nth(index)).to_have_text(str(value))


def set_threshold(page, value):
    page.locator("#det").evaluate(
        "(input, value) => { input.value = value; "
        "input.dispatchEvent(new Event('input', {bubbles: true})); }",
        str(value),
    )


def download_csv(page, name):
    with page.expect_download() as download:
        page.locator("#export").click()
    target = OUTPUT / name
    download.value.save_as(target)
    with target.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def import_json(page, document):
    page.locator("#import").set_input_files(
        {
            "name": "observations.json",
            "mimeType": "application/json",
            "buffer": json.dumps(document).encode(),
        }
    )


def check_page(page):
    page.goto(BASE)
    metric(page, 0, 18)
    metric(page, 1, 11)
    metric(page, 2, 3)
    expect(page.locator("#source")).to_have_text("Синтетическое демо")
    expect(page.locator("#notice")).to_have_text("Загружены демонстрационные данные.")
    page.screenshot(path=str(OUTPUT / "dashboard.png"), full_page=True)
    demo_csv = download_csv(page, "demo.csv")
    assert len(demo_csv) == 18
    assert {row["source"] for row in demo_csv} == {"demo"}

    page.locator("#filter").select_option("review")
    expect(page.locator("#frames tr")).to_have_count(2)
    page.locator("#filter").select_option("all")

    # Задерживаем ответ сервера: CSV обязан хранить пороги видимой таблицы,
    # даже когда пользователь уже сдвинул ползунок для следующего расчёта.
    pending = []

    def hold_summary(route):
        pending.append(route)

    page.route("**/api/summary", hold_summary)
    with page.expect_request("**/api/summary"):
        set_threshold(page, 95)
    deadline = time.monotonic() + 5
    while not pending and time.monotonic() < deadline:
        page.wait_for_timeout(10)
    assert len(pending) == 1, "Не удалось задержать запрос пересчёта."
    old_csv = download_csv(page, "pending-threshold.csv")
    assert {row["detection_threshold"] for row in old_csv} == {"0.5"}
    assert sum(int(row["animal_detections"]) for row in old_csv) == 11
    pending.pop().continue_()
    metric(page, 1, 1)
    page.unroute("**/api/summary", hold_summary)
    new_csv = download_csv(page, "updated-threshold.csv")
    assert {row["detection_threshold"] for row in new_csv} == {"0.95"}
    assert sum(int(row["animal_detections"]) for row in new_csv) == 1
    set_threshold(page, 50)
    metric(page, 1, 11)

    animal = {
        "category": "1",
        "conf": 0.9,
        "processed_classification": {
            "class": "fixture;mammalia;carnivora;canidae;vulpes;vulpes;red fox",
            "score": 0.9,
        },
    }
    document = {
        "predictions": [
            {"filepath": "fox.jpg", "detections": [animal]},
            {"filepath": "person.jpg", "detections": [{"category": "2", "conf": 0.9}]},
            {
                "filepath": "failed.jpg",
                "detections": [animal],
                "failures": ["CLASSIFIER"],
            },
        ]
    }

    # При сбое пересчёта импорт не должен менять источник старой таблицы
    # или заменять сообщение об ошибке сообщением об успешной загрузке.
    def fail_summary(route):
        route.fulfill(status=503, json={"detail": "Проверка сбоя расчёта"})

    page.route("**/api/summary", fail_summary)
    import_json(page, document)
    expect(page.locator("#notice")).to_have_text("Проверка сбоя расчёта")
    expect(page.locator("#source")).to_have_text("Синтетическое демо")
    metric(page, 0, 18)
    old_csv = download_csv(page, "failed-import.csv")
    assert len(old_csv) == 18
    assert {row["source"] for row in old_csv} == {"demo"}
    page.unroute("**/api/summary", fail_summary)

    import_json(page, document)
    expect(page.locator("#notice")).to_have_text("Результаты импортированы.")
    expect(page.locator("#source")).to_have_text("Импорт результатов")
    metric(page, 0, 3)
    metric(page, 1, 1)
    metric(page, 2, 1)
    metric(page, 4, 1)
    page.locator("#filter").select_option("review")
    expect(page.locator("#frames tr")).to_have_count(1)
    page.locator("#filter").select_option("all")
    imported_csv = download_csv(page, "imported.csv")
    assert len(imported_csv) == 3
    failed = next(row for row in imported_csv if row["file"] == "failed.jpg")
    assert failed["status"] == "error" and failed["animal_detections"] == "0"
    page.locator(".details").first.click()
    expect(page.locator("#modal")).to_be_visible()
    expect(page.locator("#object-details")).to_contain_text("Vulpes vulpes")
    page.locator("#close").click()

    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.screenshot(path=str(OUTPUT / "mobile.png"), full_page=True)


def main():
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "server.log").open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "ecowatch.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8765",
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_server(process)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                page = browser.new_page(viewport={"width": 1440, "height": 1100})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                try:
                    check_page(page)
                    assert not errors, errors
                except Exception:
                    page.screenshot(path=str(OUTPUT / "failure.png"), full_page=True)
                    raise
                finally:
                    browser.close()
        finally:
            process.terminate()
            process.wait(timeout=10)
    print("UI: demo, CSV, thresholds, import, errors, filters and mobile passed.")


if __name__ == "__main__":
    main()
