"""Запуск веб-приложения: python run.py."""

import uvicorn

if __name__ == "__main__":
    # Прототип рассчитан на локальную работу с потенциально чувствительными фото.
    uvicorn.run("ecowatch.app:app", host="127.0.0.1", port=8000)
