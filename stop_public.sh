#!/bin/bash

# Скрипт для остановки приложения

echo "Остановка приложения..."
echo ""

# Останавливаем Streamlit
STREAMLIT_PIDS=$(ps aux | grep "[s]treamlit run app.py" | awk '{print $2}')
if [ -n "$STREAMLIT_PIDS" ]; then
    echo "Остановка Streamlit..."
    echo "$STREAMLIT_PIDS" | xargs kill
    echo "Streamlit остановлен"
else
    echo "ℹStreamlit не запущен"
fi

# Останавливаем ngrok
NGROK_PIDS=$(ps aux | grep "[n]grok http" | awk '{print $2}')
if [ -n "$NGROK_PIDS" ]; then
    echo "Остановка ngrok..."
    echo "$NGROK_PIDS" | xargs kill
    echo "ngrok остановлен"
else
    echo "ℹngrok не запущен"
fi

echo ""
echo "Все процессы остановлены"

