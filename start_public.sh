#!/bin/bash

# Скрипт для публичного запуска приложения через ngrok

echo "🚀 Запуск приложения..."
echo ""

PORT=8501

echo "Запуск Streamlit на порту $PORT..."
streamlit run app.py --server.port $PORT --server.headless true > streamlit.log 2>&1 &
STREAMLIT_PID=$!

echo "Ожидание запуска Streamlit (5 секунд)..."
sleep 5

if ps -p $STREAMLIT_PID > /dev/null; then
    echo "Streamlit запущен (PID: $STREAMLIT_PID)"
    
    # Дополнительная проверка доступности порта
    if curl -s -o /dev/null -w "%{http_code}" http://localhost:$PORT | grep -q "200\|302"; then
        echo "Streamlit отвечает на http://localhost:$PORT"
    else
        echo "Streamlit запущен, но может еще инициализироваться..."
    fi
else
    echo "Ошибка запуска Streamlit"
    echo "Проверьте streamlit.log для деталей"
    exit 1
fi

echo ""
echo "Запуск ngrok tunnel на порту $PORT..."
ngrok http $PORT > ngrok.log 2>&1 &
NGROK_PID=$!

echo "Ожидание запуска ngrok (3 секунды)..."
sleep 3

if ps -p $NGROK_PID > /dev/null; then
    echo "Ngrok запущен (PID: $NGROK_PID)"
else
    echo "Ошибка запуска ngrok"
    echo "Проверьте ngrok.log для деталей"
    kill $STREAMLIT_PID 2>/dev/null
    exit 1
fi


echo ""
echo "🔍 Получение публичного URL..."
PUBLIC_URL=$(curl -s http://localhost:4040/api/tunnels | grep -o '"public_url":"https://[^"]*' | grep -o 'https://[^"]*' | head -1)

if [ -z "$PUBLIC_URL" ]; then
    echo "Не удалось автоматически получить URL"
    echo "Откройте http://localhost:4040 в браузере для просмотра ngrok dashboard"
else
    echo ""
    echo "======================================"
    echo "Приложение успешно запущено"
    echo "======================================"
    echo ""
    echo "Публичный URL:"
    echo "   $PUBLIC_URL"
    echo ""
    echo "Локальный URL:"
    echo "   http://localhost:$PORT"
    echo ""
    echo "Ngrok Dashboard:"
    echo "   http://localhost:4040"
    echo ""
    echo "======================================"
fi

echo ""
echo "Логи сохраняются в:"
echo "   • streamlit.log - логи приложения"
echo "   • ngrok.log - логи туннеля"
echo ""
echo "Для остановки приложения нажмите Ctrl+C"
echo ""

# Обработчик сигнала для корректного завершения
trap "echo ''; echo 'Остановка приложения...'; kill $STREAMLIT_PID $NGROK_PID 2>/dev/null; echo 'Приложение остановлено'; exit" INT TERM

wait $NGROK_PID $STREAMLIT_PID