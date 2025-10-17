"""
Streamlit интерфейс для мультиагентной системы анализа GitHub-репозиториев
"""

import streamlit as st
import os
from dotenv import load_dotenv
from agents import LLMClient, OrchestratorAgent


load_dotenv()


st.set_page_config(
    page_title="Анализатор репозиториев для Реестра ПО",
    page_icon="🔍",
    layout="wide"
)


st.title("Анализатор GitHub-репозиториев")

api_key = os.getenv("OPENROUTER_API_KEY")
github_token = os.getenv("GITHUB_TOKEN")
model = os.getenv("LLM_MODEL", "openai/gpt-5-nano")

# Проверка наличия API ключа
if not api_key:
    st.error("OPENROUTER_API_KEY не найден в .env файле!")
    st.info("""
    **Инструкция по настройке:**
    1. Создайте файл `.env` в корне проекта
    2. Скопируйте содержимое из `.env.example`
    3. Замените `your_openrouter_api_key_here` на ваш ключ с https://openrouter.ai/
    4. (Опционально) Добавьте GitHub Token для увеличения лимита API
    5. Перезапустите приложение
    """)
    st.stop()

if not github_token:
    st.warning("GitHub Token не указан. Лимит API: 60 запросов/час. Добавьте GITHUB_TOKEN в .env для 5000 запросов/час.")

col1, col2 = st.columns([4, 1])
with col1:
    repo_url = st.text_input(
        "URL GitHub-репозитория",
        placeholder="https://github.com/username/repository"
    )
with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    analyze_button = st.button("Анализировать", type="primary", use_container_width=True)

if analyze_button:
    if not repo_url:
        st.error("Пожалуйста, введите URL репозитория")
    else:
        try:
            with st.spinner("Анализ в процессе..."):
                llm_client = LLMClient(api_key=api_key, model=model)
                orchestrator = OrchestratorAgent(
                    llm_client=llm_client,
                    github_token=github_token,
                    max_verification_attempts=3
                )
                
                result = orchestrator.analyze_repository(repo_url)
            
            if result['success']:
                st.markdown("---")
                st.markdown("### Отчет")
                st.markdown(result['report'])
                
                st.markdown("---")
                st.markdown("### Детальная информация о зависимостях")
                
                compliance_results = result['compliance_results']
                
                for package, info in sorted(compliance_results.items()):
                    status_icon = "✅" if info['compliant'] else "❌"
                    with st.expander(f"{status_icon} {package}"):
                        col1, col2 = st.columns(2)
                        col1.markdown(f"**Лицензия:** {info['license']}")
                        col2.markdown(f"**Статус:** {'Соответствует' if info['compliant'] else 'НЕ соответствует'}")
                        st.markdown(f"**Причина:** {info['reason']}")
                
            else:
                st.error(f"❌ Ошибка: {result.get('error', 'Неизвестная ошибка')}")
                
        except Exception as e:
            st.error(f"❌ Произошла ошибка: {str(e)}")
            st.exception(e)
