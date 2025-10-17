"""
Улучшенная мультиагентная система для анализа GitHub-репозиториев
с верификацией фактов, циклом самокоррекции и асинхронной обработкой
"""

import os
import re
import json
import requests
import asyncio
import aiohttp
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict, field
from abc import ABC, abstractmethod
from enum import Enum
from github import Github
import time


# ===== БАЗОВЫЕ КЛАССЫ И ENUM =====

class AgentRole(Enum):
    """Роли агентов в системе"""
    ORCHESTRATOR = "orchestrator"
    CODE_ANALYZER = "code_analyzer"
    DEPENDENCY_EXTRACTOR = "dependency_extractor"
    LICENSE_RESEARCHER = "license_researcher"
    LEGAL_ANALYST = "legal_analyst"
    REPORT_GENERATOR = "report_generator"
    FACT_CHECKER = "fact_checker"


@dataclass
class Dependency:
    """Структура данных для зависимости"""
    name: str
    version: Optional[str] = None
    license: Optional[str] = None
    is_compliant: Optional[bool] = None
    reason: Optional[str] = None


@dataclass
class AnalysisResult:
    """Результат анализа репозитория"""
    repository_url: str
    dependencies: List[Dependency]
    compliant: bool
    summary: str
    recommendations: List[str]


@dataclass
class VerificationResult:
    """Результат верификации отчета"""
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)


class BaseAgent(ABC):
    """Базовый класс для всех агентов"""
    
    def __init__(self, role: AgentRole, llm_client: Optional['LLMClient'] = None):
        self.role = role
        self.llm_client = llm_client
    
    def get_role_name(self) -> str:
        """Возвращает название роли агента"""
        return self.role.value


# ===== RATE LIMITER =====

class RateLimiter:
    """Rate limiter для управления частотой запросов к API"""
    
    def __init__(self, max_requests_per_minute: int = 20):
        self.max_requests = max_requests_per_minute
        self.requests_timestamps = []
        self._lock = None
    
    @property
    def lock(self):
        """Ленивое создание lock при первом обращении"""
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock
    
    async def acquire(self):
        """Ожидает разрешения на выполнение запроса"""
        async with self.lock:
            now = time.time()
            self.requests_timestamps = [
                ts for ts in self.requests_timestamps 
                if now - ts < 60
            ]
            
            if len(self.requests_timestamps) >= self.max_requests:
                oldest = self.requests_timestamps[0]
                wait_time = 60 - (now - oldest)
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
                    return await self.acquire()
            
            self.requests_timestamps.append(now)
    
    async def __aenter__(self):
        await self.acquire()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass


# ===== LLM КЛИЕНТ =====

class LLMClient:
    """Клиент для работы с LLM через OpenRouter с retry логикой и асинхронностью"""
    
    def __init__(self, api_key: str, model: str = "openai/gpt-5-nano"):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.max_retries = 2
        self.base_delay = 3
        self.rate_limiter = RateLimiter(max_requests_per_minute=20)
    
    def generate(self, prompt: str, system_prompt: str = "", return_error_as_unknown: bool = False) -> str:
        """Синхронная генерация ответа от LLM с retry логикой (для обратной совместимости)"""
        try:
            loop = asyncio.get_running_loop()
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(
                    asyncio.run,
                    self.generate_async(prompt, system_prompt, return_error_as_unknown)
                )
                return future.result()
        except RuntimeError:
            return asyncio.run(
                self.generate_async(prompt, system_prompt, return_error_as_unknown)
            )
    
    async def generate_async(self, prompt: str, system_prompt: str = "", return_error_as_unknown: bool = False) -> str:
        """Асинхронная генерация ответа от LLM с retry логикой
        
        Args:
            prompt: Промпт для LLM
            system_prompt: Системный промпт
            return_error_as_unknown: Если True, возвращает 'Unknown' при ошибке вместо текста ошибки
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com",
            "X-Title": "License Analyzer"
        }
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        data = {
            "model": self.model,
            "messages": messages
        }
        
        last_error = None
        
        for attempt in range(self.max_retries):
            try:
                async with self.rate_limiter:
                    async with aiohttp.ClientSession() as session:
                        async with session.post(
                            self.base_url, 
                            headers=headers, 
                            json=data,
                            timeout=aiohttp.ClientTimeout(total=60)
                        ) as response:
                            if response.status == 429:
                                last_error = "Rate limit"
                                if attempt < self.max_retries - 1:
                                    delay = self.base_delay * (2 ** attempt)
                                    print(f"⚠️ Rate limit достигнут. Ожидание {delay}s перед повтором...")
                                    await asyncio.sleep(delay)
                                    continue
                                else:
                                    return "Unknown" if return_error_as_unknown else "Ошибка: Rate limit исчерпан"
                            
                            response.raise_for_status()
                            result = await response.json()
                            return result["choices"][0]["message"]["content"]
                
            except aiohttp.ClientResponseError as e:
                last_error = e
                if e.status >= 500 and attempt < self.max_retries - 1:
                    await asyncio.sleep(self.base_delay)
                    continue
                return "Unknown" if return_error_as_unknown else f"Ошибка: HTTP {e.status}"
                
            except asyncio.TimeoutError:
                last_error = "Timeout"
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.base_delay)
                    continue
                return "Unknown" if return_error_as_unknown else "Ошибка: Timeout"
                
            except Exception as e:
                last_error = e
                return "Unknown" if return_error_as_unknown else f"Ошибка: {str(e)}"
        
        return "Unknown" if return_error_as_unknown else f"Ошибка: {str(last_error)}"

    async def generate_structured_async(self, 
                                       prompt: str, 
                                       system_prompt: str = "",
                                       response_format: Optional[Dict] = None,
                                       temperature: float = 0.7) -> Dict:
        """Генерация структурированного ответа с JSON схемой"""
        
        enhanced_prompt = prompt
        if response_format:
            enhanced_prompt += f"\n\nОтвет ДОЛЖЕН быть валидным JSON в формате:\n{json.dumps(response_format, indent=2, ensure_ascii=False)}"
        
        enhanced_system = f"""{system_prompt}

КРИТИЧЕСКИ ВАЖНО: Отвечай только валидным JSON. Никакого дополнительного текста до или после JSON.
Думай пошагово, но выводи только финальный JSON результат."""
        
        response = await self.generate_async(enhanced_prompt, enhanced_system)
        
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except:
                    pass
            return {"error": "Не удалось распарсить JSON", "raw": response}


# ===== ПРОМПТ ШАБЛОНЫ =====

class PromptTemplates:
    """Структурированные шаблоны промптов"""
    
    @staticmethod
    def license_identification(package_name: str, ecosystem: str = "unknown") -> str:
        """Промпт для определения лицензии пакета"""
        return f"""Ты - эксперт по лицензированию программного обеспечения. Определи тип лицензии для указанного пакета.

Пакет: {package_name}
Экосистема: {ecosystem}

Инструкции:
1. Учти типичные лицензии для экосистемы {ecosystem}
2. Проанализируй название пакета на предмет подсказок о лицензии
3. Рассмотри типичное использование пакета

ВАЖНО: Верни ТОЛЬКО стандартное название лицензии (например: MIT, Apache-2.0, GPL-3.0, BSD-3-Clause).

Если лицензия неизвестна, верни: Unknown

Твой ответ (только название лицензии):"""
    
    @staticmethod
    def dependency_extraction_llm(file_type: str, filename: str, content: str) -> str:
        """Промпт для извлечения зависимостей с помощью LLM (для сложных случаев)"""
        return f"""Ты - эксперт по анализу конфигурационных файлов зависимостей. Извлеки ВСЕ зависимости из предоставленного файла.

Тип файла: {file_type}
Имя файла: {filename}
Содержимое:
```
{content[:1000]}...
```

Инструкции:
1. Правильно распарси формат файла
2. Извлеки как production, так и development зависимости
3. Нормализуй имена пакетов (убери версии и операторы)
4. Обработай специальные случаи (git-зависимости, локальные пути и т.д.)

Формат ответа (JSON):
{{
    "dependencies": [
        {{
            "name": "имя_пакета",
            "type": "production|development|test"
        }}
    ]
}}

Твой ответ (только JSON):"""
    
    @staticmethod
    def report_generation(repo_url: str, total: int, compliant: int, non_compliant: int, 
                         issues: List[str], feedback: Optional[str] = None) -> str:
        """Промпт для генерации профессионального отчета"""
        
        issues_text = "\n".join(issues) if issues else "Все зависимости соответствуют требованиям"
        feedback_section = ""
        if feedback:
            feedback_section = f"\n\n⚠️ УЧТИ ОБРАТНУЮ СВЯЗЬ ОТ ВЕРИФИКАТОРА:\n{feedback}\n"
        
        return f"""Ты - эксперт по лицензионному анализу программного обеспечения. Создай профессиональный отчет о соответствии требованиям реестра.

ДАННЫЕ АНАЛИЗА:
- Репозиторий: {repo_url}
- Всего зависимостей: {total}
- Соответствуют требованиям: {compliant}
- Не соответствуют: {non_compliant}

Несоответствующие зависимости:
{issues_text}
{feedback_section}

СТРУКТУРА ОТЧЕТА (используй ТОЧНО эти разделы):

## ВЫВОД О СООТВЕТСТВИИ
[Четкое решение: "✅ Проект СООТВЕТСТВУЕТ требованиям" или "❌ Проект НЕ СООТВЕТСТВУЕТ требованиям"]
[Краткое объяснение в 1-2 предложениях]

## СТАТИСТИКА ЛИЦЕНЗИРОВАНИЯ
[Точные цифры: "Из {total} зависимостей: {compliant} соответствуют требованиям, {non_compliant} не соответствуют"]
[Процент соответствия, если уместно]

## АНАЛИЗ ПРОБЛЕМНЫХ ЗАВИСИМОСТЕЙ
[Если есть проблемы: список в формате "• `пакет` — лицензия типа — причина"]
[Если проблем нет: "Проблемных зависимостей не обнаружено"]

## РЕКОМЕНДАЦИИ ПО УСТРАНЕНИЮ
[Если нет проблем: "Проект готов к включению в Реестр. Рекомендуется периодически проверять лицензии при обновлении зависимостей"]
[Если есть проблемы: конкретные шаги для каждой проблемной зависимости]

## ОЦЕНКА РИСКОВ
[Краткая оценка юридических рисков и рекомендации]

ТРЕБОВАНИЯ К ЯЗЫКУ:
- Профессиональный, но доступный стиль
- Точность с числами - используй фактические данные
- Избегай повторений информации
- Используй четкие заголовки разделов
- Конкретные названия пакетов и лицензий
- Действенные рекомендации

НЕ используй фразы: "передавать на проверку", "доходить до соответствия", "пересдавать лицензии"
Используй: "проверить", "обеспечить соответствие", "заменить на", "уточнить лицензию"

Твой отчет:"""
    
    @staticmethod
    def fact_verification(report: str, facts: Dict[str, Dict]) -> str:
        """Промпт для верификации фактов в отчете"""
        
        facts_list = []
        for package, info in facts.items():
            facts_list.append(
                f"• Пакет: {package} | Лицензия: {info['license']} | "
                f"Соответствие: {'Да' if info['compliant'] else 'Нет'} | "
                f"Причина: {info['reason']}"
            )
        
        facts_text = "\n".join(facts_list)
        
        return f"""Ты - агент-верификатор. Твоя задача - проверить отчет на фактические ошибки и качество текста.

ФАКТИЧЕСКИЕ ДАННЫЕ (эталон):
{facts_text}

ОТЧЕТ ДЛЯ ПРОВЕРКИ:
{report}

ПРОВЕРЬ СЛЕДУЮЩЕЕ:

1. ФАКТЫ (критично):
   - Все названия пакетов указаны правильно?
   - Лицензии соответствуют фактическим?
   - Вывод о соответствии корректен?
   - Статистика точная (количество зависимостей, соответствующих/несоответствующих)?
   - Проблемные зависимости перечислены полностью?

2. КАЧЕСТВО ЯЗЫКА (важно):
   - Нет грамматических ошибок?
   - Нет дублирования информации?
   - Профессиональный стиль?
   - Нет неестественных фраз типа "пересдавать", "передавать", "доходить до соответствия"?
   - Логичная структура?

3. ПОЛНОТА (важно):
   - Присутствуют все обязательные разделы?
   - Информация достаточно детальна?

ФОРМАТ ОТВЕТА:

Если всё правильно:
OK

Если есть ошибки:
ОШИБКА:
[Перечисли конкретные проблемы по пунктам]

Будь строгим и внимательным!

Твой ответ:"""


# ===== АГЕНТЫ =====

class CodeAnalyzerAgent(BaseAgent):
    """Агент-Анализатор кода: сканирует репозиторий и находит файлы с зависимостями"""
    
    def __init__(self, github_token: Optional[str] = None, llm_client: Optional[LLMClient] = None):
        super().__init__(AgentRole.CODE_ANALYZER, llm_client)
        self.github = Github(github_token) if github_token else Github()
        self.dependency_files = {
            # Python
            'requirements.txt': 'python',
            'requirements-dev.txt': 'python',
            'requirements-test.txt': 'python',
            'requirements-prod.txt': 'python',
            'dev-requirements.txt': 'python',
            'test-requirements.txt': 'python',
            'requirements*.txt': 'python',  # Wildcard для любых requirements-*.txt
            'setup.py': 'python',
            'setup.cfg': 'python',
            'Pipfile': 'python',
            'Pipfile.lock': 'python',
            'pyproject.toml': 'python',
            'poetry.lock': 'python',
            'conda.yml': 'python',
            'conda.yaml': 'python',
            'environment.yml': 'python',
            'environment.yaml': 'python',
            
            # Node.js / JavaScript
            'package.json': 'nodejs',
            'package-lock.json': 'nodejs',
            'yarn.lock': 'nodejs',
            'pnpm-lock.yaml': 'nodejs',
            'bower.json': 'nodejs',
            
            # Java / JVM
            'pom.xml': 'java',
            'build.gradle': 'java',
            'build.gradle.kts': 'java',
            'gradle.lockfile': 'java',
            'ivy.xml': 'java',
            
            # .NET / C#
            'packages.config': 'dotnet',
            'project.json': 'dotnet',
            '*.csproj': 'dotnet',
            'paket.dependencies': 'dotnet',
            
            # Ruby
            'Gemfile': 'ruby',
            'Gemfile.lock': 'ruby',
            '*.gemspec': 'ruby',
            
            # PHP
            'composer.json': 'php',
            'composer.lock': 'php',
            
            # Go
            'go.mod': 'go',
            'go.sum': 'go',
            'Gopkg.toml': 'go',
            'Gopkg.lock': 'go',
            
            # Rust
            'Cargo.toml': 'rust',
            'Cargo.lock': 'rust',
            
            # Swift
            'Package.swift': 'swift',
            'Package.resolved': 'swift',
            'Podfile': 'swift',
            'Podfile.lock': 'swift',
            'Cartfile': 'swift',
            
            # Scala
            'build.sbt': 'scala',
            
            # Elixir
            'mix.exs': 'elixir',
            'mix.lock': 'elixir',
            
            # Dart / Flutter
            'pubspec.yaml': 'dart',
            'pubspec.lock': 'dart',
            
            # R
            'DESCRIPTION': 'r',
            
            # Haskell
            'stack.yaml': 'haskell',
            '*.cabal': 'haskell',
            
            # Lua
            'rockspec': 'lua',
            
            # Perl
            'cpanfile': 'perl',
            'META.yml': 'perl',
            'META.json': 'perl',
            
            # Clojure
            'project.clj': 'clojure',
            'deps.edn': 'clojure',
        }
    
    def analyze_repository(self, repo_url: str) -> Dict:
        """Анализирует репозиторий и возвращает информацию о зависимостях"""
        try:
            repo_name = repo_url.replace('https://github.com/', '').replace('http://github.com/', '').strip('/')
            
            rate_limit = self.github.get_rate_limit()
            core_limit = rate_limit.core
            
            if core_limit.remaining < 10:
                reset_time = core_limit.reset
                minutes_until_reset = (reset_time.timestamp() - time.time()) / 60
                return {
                    'error': f'⚠️ Лимит GitHub API исчерпан. Осталось запросов: {core_limit.remaining}/{core_limit.limit}. '
                            f'Лимит обновится через {int(minutes_until_reset)} минут.\n\n'
                            f'💡 Решение: Добавьте GitHub Token в боковой панели для увеличения лимита до 5000 запросов/час.\n'
                            f'Получить токен: https://github.com/settings/tokens (достаточно прав "public_repo")'
                }
            
            repo = self.github.get_repo(repo_name)
            
            result = {
                'repository': repo_name,
                'dependency_files': [],
                'raw_dependencies': [],
                'rate_limit_info': {
                    'remaining': core_limit.remaining,
                    'limit': core_limit.limit
                },
                '_seen_paths': set()  
            }
            
            contents = repo.get_contents("")
            self._search_dependency_files(repo, contents, result)
            
            result.pop('_seen_paths', None)
            
            return result
            
        except Exception as e:
            error_msg = str(e)
            if '403' in error_msg or 'rate limit' in error_msg.lower():
                return {
                    'error': f'Превышен лимит GitHub API (403 Forbidden).\n\n'
                            f'Без токена: 60 запросов/час\n'
                            f'С токеном: 5000 запросов/час\n\n'
                            f'Решение: Добавьте GitHub Token в боковой панели.\n'
                            f'Получить токен: https://github.com/settings/tokens (достаточно прав "public_repo")\n\n'
                            f'Оригинальная ошибка: {error_msg}'
                }
            elif '404' in error_msg:
                return {'error': f'Репозиторий не найден: {repo_name}\n\nПроверьте правильность URL.'}
            else:
                return {'error': f'Ошибка при анализе репозитория: {error_msg}'}
    
    def _search_dependency_files(self, repo, contents, result, path=""):
        """Рекурсивный поиск файлов с зависимостями"""
        try:
            for content in contents:
                if content.type == "dir":
                    if content.name in ['.git', 'node_modules', '__pycache__', 'venv', '.env', 'dist', 'build', 'target']:
                        continue
                    try:
                        new_contents = repo.get_contents(content.path)
                        self._search_dependency_files(repo, new_contents, result, content.path)
                    except:
                        continue
                else:
                    if content.name in self.dependency_files:
                        file_type = self.dependency_files[content.name]
                        self._add_dependency_file(content, file_type, result)
                    else:
                        for pattern, file_type in self.dependency_files.items():
                            if '*' in pattern:
                                if self._match_wildcard(content.name, pattern):
                                    self._add_dependency_file(content, file_type, result)
                                    break
        except Exception as e:
            pass
    
    def _match_wildcard(self, filename: str, pattern: str) -> bool:
        """Проверяет соответствие имени файла wildcard паттерну
        
        Поддерживает:
        - *.ext (например, *.csproj)
        - prefix* (например, requirements*)
        - prefix*.ext (например, requirements*.txt)
        """
        if '*' not in pattern:
            return filename == pattern
        
        if pattern.startswith('*'):
            return filename.endswith(pattern[1:])
        elif pattern.endswith('*'):
            return filename.startswith(pattern[:-1])
        else:
            parts = pattern.split('*', 1)
            prefix = parts[0]
            suffix = parts[1]
            return filename.startswith(prefix) and filename.endswith(suffix)
    
    def _add_dependency_file(self, content, file_type, result):
        """Добавляет файл зависимостей в результаты (с защитой от дубликатов)"""
        try:
            if content.path in result.get('_seen_paths', set()):
                return
            
            file_content = content.decoded_content.decode('utf-8')
            result['dependency_files'].append({
                'name': content.name,
                'path': content.path,
                'type': file_type,
                'content': file_content
            })
            
            result['_seen_paths'].add(content.path)
        except:
            pass


class DependencyExtractorAgent(BaseAgent):
    """Улучшенный агент для извлечения зависимостей с использованием LLM для сложных случаев"""
    
    def __init__(self, llm_client: LLMClient):
        super().__init__(AgentRole.DEPENDENCY_EXTRACTOR, llm_client)
        self.use_llm_fallback = True  # Использовать LLM для сложных случаев
    
    def extract_dependencies(self, dependency_files: List[Dict]) -> List[str]:
        """Извлекает список зависимостей из файлов с использованием программного парсинга и LLM для сложных случаев"""
        all_dependencies = set()
        
        for file_info in dependency_files:
            file_type = file_info['type']
            content = file_info['content']
            filename = file_info['name']
            
            deps = self._extract_programmatically(file_type, content, filename)
            
            if self.use_llm_fallback and (not deps or len(deps) < 3) and len(content) > 50:
                llm_deps = self._extract_with_llm(file_type, filename, content)
                if llm_deps:
                    deps.extend(llm_deps)
            
            all_dependencies.update(deps)
        
        return list(all_dependencies)
    
    def _extract_programmatically(self, file_type: str, content: str, filename: str) -> List[str]:
        """Программное извлечение зависимостей"""
        if file_type == 'python':
            return self._extract_python_dependencies(content, filename)
        elif file_type == 'nodejs':
            return self._extract_nodejs_dependencies(content)
        elif file_type == 'java':
            return self._extract_java_dependencies(content)
        elif file_type == 'dotnet':
            return self._extract_dotnet_dependencies(content, filename)
        elif file_type == 'ruby':
            return self._extract_ruby_dependencies(content)
        elif file_type == 'php':
            return self._extract_php_dependencies(content)
        elif file_type == 'go':
            return self._extract_go_dependencies(content)
        elif file_type == 'rust':
            return self._extract_rust_dependencies(content)
        else:
            return []
    
    def _extract_with_llm(self, file_type: str, filename: str, content: str) -> List[str]:
        """Извлечение зависимостей с помощью LLM для сложных случаев"""
        try:
            prompt = PromptTemplates.dependency_extraction_llm(file_type, filename, content)
            response = self.llm_client.generate(prompt, return_error_as_unknown=False)
            
            try:
                result = json.loads(response)
                if 'dependencies' in result:
                    return [dep['name'] for dep in result['dependencies'] if 'name' in dep]
            except json.JSONDecodeError:
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                    if 'dependencies' in result:
                        return [dep['name'] for dep in result['dependencies'] if 'name' in dep]
        except Exception as e:
            print(f"⚠️ LLM fallback для извлечения зависимостей не сработал: {e}")
        
        return []
    
    def _extract_python_dependencies(self, content: str, filename: str) -> List[str]:
        """Извлечение Python зависимостей"""
        dependencies = []
        
        if filename == 'requirements.txt':
            for line in content.split('\n'):
                line = line.strip()
                if line and not line.startswith('#'):
                    # Удаляем версии и операторы сравнения
                    dep = re.split(r'[=<>!]', line)[0].strip()
                    if dep:
                        dependencies.append(dep)
        
        elif filename == 'setup.py':
            match = re.search(r'install_requires\s*=\s*\[(.*?)\]', content, re.DOTALL)
            if match:
                requires = match.group(1)
                for line in requires.split(','):
                    line = line.strip().strip('"').strip("'")
                    if line:
                        dep = re.split(r'[=<>!]', line)[0].strip()
                        if dep:
                            dependencies.append(dep)
        
        elif filename == 'pyproject.toml':
            in_dependencies = False
            for line in content.split('\n'):
                if 'dependencies' in line and '=' in line:
                    in_dependencies = True
                    continue
                if in_dependencies:
                    if line.strip().startswith('['):
                        in_dependencies = False
                    else:
                        match = re.search(r'["\']([^"\'>=<]+)', line)
                        if match:
                            dependencies.append(match.group(1))
        
        return dependencies
    
    def _extract_nodejs_dependencies(self, content: str) -> List[str]:
        """Извлечение Node.js зависимостей"""
        try:
            package_json = json.loads(content)
            dependencies = []
            
            if 'dependencies' in package_json:
                dependencies.extend(package_json['dependencies'].keys())
            if 'devDependencies' in package_json:
                dependencies.extend(package_json['devDependencies'].keys())
            
            return dependencies
        except:
            return []
    
    def _extract_java_dependencies(self, content: str) -> List[str]:
        """Извлечение Java зависимостей (упрощенно)"""
        dependencies = []
        
        artifact_pattern = r'<artifactId>(.*?)</artifactId>'
        matches = re.findall(artifact_pattern, content)
        dependencies.extend(matches)
        
        if 'implementation' in content or 'compile' in content:
            dep_pattern = r'["\']([^:"\']+):([^:"\']+):'
            matches = re.findall(dep_pattern, content)
            dependencies.extend([f"{group}:{artifact}" for group, artifact in matches])
        
        return dependencies
    
    def _extract_dotnet_dependencies(self, content: str, filename: str) -> List[str]:
        """Извлечение .NET/C# зависимостей"""
        dependencies = []
        
        if filename.endswith('.csproj'):
            package_pattern = r'<PackageReference\s+Include="([^"]+)"'
            matches = re.findall(package_pattern, content, re.IGNORECASE)
            dependencies.extend(matches)
        
        elif filename == 'packages.config':
            package_pattern = r'<package\s+id="([^"]+)"'
            matches = re.findall(package_pattern, content, re.IGNORECASE)
            dependencies.extend(matches)
        
        elif filename == 'project.json':
            try:
                data = json.loads(content)
                if 'dependencies' in data:
                    dependencies.extend(data['dependencies'].keys())
            except:
                pass
        
        return dependencies
    
    def _extract_ruby_dependencies(self, content: str) -> List[str]:
        """Извлечение Ruby зависимостей из Gemfile"""
        dependencies = []
        
        gem_pattern = r"gem\s+['\"]([^'\"]+)['\"]"
        matches = re.findall(gem_pattern, content)
        dependencies.extend(matches)
        
        return dependencies
    
    def _extract_php_dependencies(self, content: str) -> List[str]:
        """Извлечение PHP зависимостей из composer.json"""
        dependencies = []
        
        try:
            data = json.loads(content)
            if 'require' in data:
                dependencies.extend([k for k in data['require'].keys() if k != 'php'])
            if 'require-dev' in data:
                dependencies.extend([k for k in data['require-dev'].keys() if k != 'php'])
        except:
            pass
        
        return dependencies
    
    def _extract_go_dependencies(self, content: str) -> List[str]:
        """Извлечение Go зависимостей из go.mod"""
        dependencies = []
        
        require_pattern = r'require\s+([^\s]+)'
        matches = re.findall(require_pattern, content)
        dependencies.extend(matches)
        
        return dependencies
    
    def _extract_rust_dependencies(self, content: str) -> List[str]:
        """Извлечение Rust зависимостей из Cargo.toml"""
        dependencies = []
        
        in_dependencies = False
        for line in content.split('\n'):
            line = line.strip()
            if line == '[dependencies]':
                in_dependencies = True
                continue
            elif line.startswith('[') and in_dependencies:
                in_dependencies = False
            elif in_dependencies and '=' in line:
                dep_name = line.split('=')[0].strip()
                if dep_name and not dep_name.startswith('#'):
                    dependencies.append(dep_name)
        
        return dependencies


class LicenseResearcherAgent(BaseAgent):
    """Агент-Исследователь лицензий: определяет лицензии для зависимостей с асинхронной обработкой"""
    
    # Нормализация распространенных вариантов лицензий
    LICENSE_NORMALIZATIONS = {
        'apache-2.0': 'Apache 2.0',
        'apache 2': 'Apache 2.0',
        'apache2': 'Apache 2.0',
        'apache license 2.0': 'Apache 2.0',
        'apache license, version 2.0': 'Apache 2.0',
        'bsd-3-clause': 'BSD-3-Clause',
        'bsd-2-clause': 'BSD-2-Clause',
        'new bsd': 'BSD-3-Clause',
        'simplified bsd': 'BSD-2-Clause',
        'bsd 3-clause': 'BSD-3-Clause',
        'gpl-3.0': 'GPL-3.0',
        'gpl-2.0': 'GPL-2.0',
        'gplv3': 'GPL-3.0',
        'gplv2': 'GPL-2.0',
        'lgpl-3.0': 'LGPL-3.0',
        'lgpl-2.1': 'LGPL-2.1',
        'agpl-3.0': 'AGPL-3.0',
    }
    
    def __init__(self, llm_client: LLMClient):
        super().__init__(AgentRole.LICENSE_RESEARCHER, llm_client)
        self.cache = {}
        self.api_stats = {'pypi': 0, 'npm': 0, 'crates': 0, 'rubygems': 0, 'nuget': 0, 'llm': 0}
        self.rate_limit_hit = False
        self.consecutive_429_errors = 0
    
    def research_licenses(self, dependencies: List[str]) -> Dict[str, str]:
        """Исследует лицензии для списка зависимостей"""
        licenses = {}
        
        for i, dep in enumerate(dependencies):
            license_info = self._get_license_info(dep)
            licenses[dep] = license_info
            
            if i < len(dependencies) - 1:  
                time.sleep(0.5)  
        
        return licenses
    
    def get_stats(self) -> Dict[str, int]:
        """Возвращает статистику использования источников"""
        return self.api_stats.copy()
    
    def _get_license_info(self, package_name: str) -> str:
        """Получает информацию о лицензии для конкретного пакета"""
        if package_name in self.cache:
            return self.cache[package_name]
        
        license_info = None
        
        license_info = self._try_pypi(package_name)
        if license_info:
            self.api_stats['pypi'] += 1
            normalized = self._normalize_license(license_info)
            self.cache[package_name] = normalized
            return normalized
        
        license_info = self._try_npm(package_name)
        if license_info:
            self.api_stats['npm'] += 1
            normalized = self._normalize_license(license_info)
            self.cache[package_name] = normalized
            return normalized
        
        license_info = self._try_crates_io(package_name)
        if license_info:
            self.api_stats['crates'] += 1
            normalized = self._normalize_license(license_info)
            self.cache[package_name] = normalized
            return normalized
        
        license_info = self._try_rubygems(package_name)
        if license_info:
            self.api_stats['rubygems'] += 1
            normalized = self._normalize_license(license_info)
            self.cache[package_name] = normalized
            return normalized
        
        license_info = self._try_nuget(package_name)
        if license_info:
            self.api_stats['nuget'] += 1
            normalized = self._normalize_license(license_info)
            self.cache[package_name] = normalized
            return normalized
        
        license_info = self._try_llm(package_name)
        self.api_stats['llm'] += 1
        normalized = self._normalize_license(license_info)
        self.cache[package_name] = normalized
        return normalized
    
    def _normalize_license(self, license_name: str) -> str:
        """Нормализует название лицензии к стандартному виду"""
        if not license_name or not license_name.strip():
            return 'Unknown'
        
        license_lower = license_name.lower().strip()
        
        if license_lower in self.LICENSE_NORMALIZATIONS:
            return self.LICENSE_NORMALIZATIONS[license_lower]
        
        for variant, normalized in self.LICENSE_NORMALIZATIONS.items():
            if variant in license_lower:
                return normalized
        
        return license_name.strip()
    
    def _try_pypi(self, package_name: str) -> Optional[str]:
        """Получение лицензии из PyPI с улучшенным парсингом"""
        try:
            response = requests.get(f"https://pypi.org/pypi/{package_name}/json", timeout=10)
            if response.status_code == 200:
                data = response.json()
                info = data.get('info', {})
                
                license_info = info.get('license', '').strip()
                if license_info and license_info not in ['', 'UNKNOWN', 'Unknown']:
                    return license_info
                
                classifiers = info.get('classifiers', [])
                for classifier in classifiers:
                    if 'License ::' in classifier:
                        parts = classifier.split('::')
                        if len(parts) >= 3:
                            license_name = parts[-1].strip().replace(' License', '')
                            return license_name
        except:
            pass
        return None
    
    def _try_npm(self, package_name: str) -> Optional[str]:
        """Получение лицензии из npm registry"""
        try:
            response = requests.get(f"https://registry.npmjs.org/{package_name}", timeout=10)
            if response.status_code == 200:
                data = response.json()
                
                license_info = data.get('license')
                if license_info:
                    if isinstance(license_info, str):
                        return license_info
                    elif isinstance(license_info, dict):
                        return license_info.get('type', None)
        except:
            pass
        return None
    
    def _try_crates_io(self, package_name: str) -> Optional[str]:
        """Получение лицензии из crates.io (Rust)"""
        try:
            response = requests.get(
                f"https://crates.io/api/v1/crates/{package_name}",
                headers={'User-Agent': 'License-Analyzer/1.0'},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                crate = data.get('crate', {})
                license_info = crate.get('license')
                if license_info:
                    return license_info
        except:
            pass
        return None
    
    def _try_rubygems(self, package_name: str) -> Optional[str]:
        """Получение лицензии из RubyGems"""
        try:
            response = requests.get(
                f"https://rubygems.org/api/v1/gems/{package_name}.json",
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                licenses = data.get('licenses')
                if licenses:
                    if isinstance(licenses, list) and len(licenses) > 0:
                        return licenses[0]
                    elif isinstance(licenses, str):
                        return licenses
        except:
            pass
        return None
    
    def _try_nuget(self, package_name: str) -> Optional[str]:
        """Получение лицензии из NuGet (.NET)"""
        try:
            response = requests.get(
                f"https://api.nuget.org/v3/registration5-semver1/{package_name.lower()}/index.json",
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                items = data.get('items', [])
                if items:
                    last_item = items[-1]
                    catalog_entries = last_item.get('items', [])
                    if catalog_entries:
                        latest = catalog_entries[-1]
                        catalog_entry = latest.get('catalogEntry', {})
                        
                        license_expression = catalog_entry.get('licenseExpression', '')
                        license_url = catalog_entry.get('licenseUrl', '')
                        
                        if license_expression:
                            return license_expression
                        elif license_url:
                            url_lower = license_url.lower()
                            if 'mit' in url_lower:
                                return 'MIT'
                            elif 'apache' in url_lower:
                                return 'Apache 2.0'
                            elif 'bsd' in url_lower:
                                return 'BSD'
        except:
            pass
        return None
    
    def _try_llm(self, package_name: str) -> str:
        """Использует LLM промпт для определения лицензии"""
        
        if self.rate_limit_hit or self.consecutive_429_errors >= 3:
            return "Unknown"
        
        prompt = PromptTemplates.license_identification(package_name, "unknown")

        result = self.llm_client.generate(prompt, return_error_as_unknown=True)
        
        if "Rate limit" in result or "429" in result or result == "Unknown":
            self.consecutive_429_errors += 1
            if self.consecutive_429_errors >= 3:
                self.rate_limit_hit = True
                print("⚠️ LLM Rate limit исчерпан. Дальнейшие запросы к LLM будут пропущены.")
        else:
            self.consecutive_429_errors = 0
        
        return result.strip()


class LegalAnalystAgent(BaseAgent):
    """Агент-Юридический аналитик: проверяет соответствие лицензий требованиям"""
    
    def __init__(self, llm_client: Optional[LLMClient] = None):
        super().__init__(AgentRole.LEGAL_ANALYST, llm_client)
    
    ALLOWED_LICENSES = {
        'mit': 'MIT - пермиссивная лицензия',
        'apache 2.0': 'Apache 2.0 - пермиссивная лицензия с патентной защитой',
        'apache-2.0': 'Apache 2.0 - пермиссивная лицензия',
        'apache': 'Apache - пермиссивная лицензия',
        'bsd-3-clause': 'BSD-3-Clause - пермиссивная лицензия',
        'bsd-2-clause': 'BSD-2-Clause - пермиссивная лицензия',
        'bsd': 'BSD - пермиссивная лицензия',
        'new bsd': 'BSD-3-Clause - пермиссивная лицензия',
        'simplified bsd': 'BSD-2-Clause - пермиссивная лицензия',
        'isc': 'ISC - пермиссивная лицензия (эквивалентна MIT)',
        'unlicense': 'Unlicense - публичное достояние',
        'cc0': 'CC0 - публичное достояние',
        'public domain': 'Public Domain - общественное достояние',
        'wtfpl': 'WTFPL - максимально пермиссивная лицензия',
        '0bsd': '0BSD - BSD без условий',
        'zlib': 'Zlib - пермиссивная лицензия',
        'boost': 'Boost Software License - пермиссивная',
        'python': 'Python Software Foundation - пермиссивная',
    }
    
    FORBIDDEN_LICENSES = {
        # КРИТИЧНО - коммерческие ограничения
        'cc-by-nc': ('КРИТИЧНО', 'запрещает коммерческое использование'),
        'cc by-nc': ('КРИТИЧНО', 'запрещает коммерческое использование'),
        'non-commercial': ('КРИТИЧНО', 'ограничивает коммерческое использование'),
        
        # КРИТИЧНО - сильный копилефт
        'agpl-3.0': ('КРИТИЧНО', 'AGPL - сильнейший копилефт, требует раскрытия кода даже при сетевом использовании'),
        'agpl': ('КРИТИЧНО', 'AGPL - сильнейший копилефт'),
        
        # ЗАПРЕЩЕНО - GPL копилефт (проверяем от специфичного к общему)
        'gpl-3.0': ('ЗАПРЕЩЕНО', 'GPL-3.0 - сильная копилефтная лицензия'),
        'gpl-2.0': ('ЗАПРЕЩЕНО', 'GPL-2.0 - сильная копилефтная лицензия'),
        'gplv3': ('ЗАПРЕЩЕНО', 'GPL-3.0 - копилефтная лицензия'),
        'gplv2': ('ЗАПРЕЩЕНО', 'GPL-2.0 - копилефтная лицензия'),
        
        # НЕ РЕКОМЕНДУЕТСЯ - слабый копилефт
        'lgpl': ('НЕ РЕКОМЕНДУЕТСЯ', 'LGPL - слабая копилефтная лицензия'),
        'mpl': ('НЕ РЕКОМЕНДУЕТСЯ', 'Mozilla Public License - слабый копилефт'),
        'epl': ('НЕ РЕКОМЕНДУЕТСЯ', 'Eclipse Public License - слабый копилефт'),
        'cpl': ('НЕ РЕКОМЕНДУЕТСЯ', 'Common Public License - слабый копилефт'),
        
        # Другие проблемные
        'cc-by-nd': ('ЗАПРЕЩЕНО', 'запрещает модификации'),
        'cc-by-sa': ('НЕ РЕКОМЕНДУЕТСЯ', 'требует распространения под той же лицензией'),
    }
    
    def analyze_compliance(self, licenses: Dict[str, str]) -> Dict[str, Dict]:
        """Анализирует соответствие лицензий требованиям реестра"""
        compliance_results = {}
        
        for package, license_name in licenses.items():
            is_compliant, reason = self._check_license_compliance(license_name)
            compliance_results[package] = {
                'license': license_name,
                'compliant': is_compliant,
                'reason': reason
            }
        
        return compliance_results
    
    def _check_license_compliance(self, license_name: str) -> Tuple[bool, str]:
        """Проверяет соответствие конкретной лицензии с умным анализом"""
        license_lower = license_name.lower().strip()
        
        # 1. Проверка на неизвестную/пустую лицензию
        if license_lower in ['unknown', '', 'none']:
            return False, "⚠️ Лицензия не определена - требуется уточнение"
        
        # 2. Проверка на dual-license (MIT OR GPL, MIT/Apache и т.д.)
        if self._is_dual_license(license_lower):
            return self._check_dual_license(license_name)
        
        # 3. Проверка на запрещенные лицензии (ВАЖНО: от специфичных к общим)
        # Сортируем по длине ключа в обратном порядке
        sorted_forbidden = sorted(self.FORBIDDEN_LICENSES.items(), key=lambda x: len(x[0]), reverse=True)
        
        for forbidden_key, (severity, reason) in sorted_forbidden:
            if forbidden_key in license_lower:
                # Специальная защита: "lgpl" не должна срабатывать на "gpl"
                # Проверяем, что это точное совпадение или часть слова
                if forbidden_key == 'gpl' and ('lgpl' in license_lower or 'agpl' in license_lower):
                    continue
                
                return False, f"❌ {severity}: {reason}"
        
        # 4. Проверка на разрешенные лицензии (от специфичных к общим)
        sorted_allowed = sorted(self.ALLOWED_LICENSES.items(), key=lambda x: len(x[0]), reverse=True)
        
        for allowed_key, description in sorted_allowed:
            if allowed_key in license_lower:
                return True, f"✅ {description}"
        
        # 5. Если лицензия не распознана
        return False, f"⚠️ Нестандартная лицензия '{license_name}' требует ручной проверки"
    
    def _is_dual_license(self, license_lower: str) -> bool:
        """Проверяет, является ли лицензия dual/multi-license"""
        dual_indicators = [' or ', ' / ', '/', ' and ']
        return any(indicator in license_lower for indicator in dual_indicators)
    
    def _check_dual_license(self, license_name: str) -> Tuple[bool, str]:
        """Умная проверка dual-license (например, MIT OR GPL-2.0)"""
        license_lower = license_name.lower()
        
        separator = None
        for sep in [' or ', ' / ', '/', ' and ']:
            if sep in license_lower:
                separator = sep
                break
        
        if not separator:
            return False, "⚠️ Не удалось распарсить dual-license"
        
        parts = [part.strip() for part in license_name.split(separator)]
        
        results = []
        for part in parts:
            part_lower = part.lower().strip()
            
            is_compliant = False
            reason = ""
            
            found_forbidden = False
            for forbidden_key, (severity, forbidden_reason) in self.FORBIDDEN_LICENSES.items():
                if forbidden_key in part_lower:
                    if forbidden_key == 'gpl' and ('lgpl' in part_lower or 'agpl' in part_lower):
                        continue
                    is_compliant = False
                    reason = f"❌ {severity}: {forbidden_reason}"
                    found_forbidden = True
                    break
            
            if not found_forbidden:
                for allowed_key, description in self.ALLOWED_LICENSES.items():
                    if allowed_key in part_lower:
                        is_compliant = True
                        reason = f"✅ {description}"
                        break
                
                if not reason:
                    is_compliant = False
                    reason = "⚠️ Неизвестная лицензия"
            
            results.append((part, is_compliant, reason))
        
        if 'or' in separator or '/' in separator:
            compliant_licenses = [part for part, compliant, _ in results if compliant]
            if compliant_licenses:
                return True, f"✅ Dual-license: можно использовать {compliant_licenses[0]}"
            else:
                return False, f"❌ Dual-license: все варианты проблемные ({', '.join([p for p, _, _ in results])})"
        
        else:
            if all(compliant for _, compliant, _ in results):
                return True, f"✅ Multi-license: все лицензии разрешены"
            else:
                problematic = [part for part, compliant, _ in results if not compliant]
                return False, f"❌ Multi-license: проблемные лицензии: {', '.join(problematic)}"


class ReportGeneratorAgent(BaseAgent):
    """Агент-Генератор отчета: формирует итоговый отчет с промптами"""
    
    def __init__(self, llm_client: LLMClient):
        super().__init__(AgentRole.REPORT_GENERATOR, llm_client)
    
    def generate_report(self, 
                       repository_url: str,
                       compliance_results: Dict[str, Dict],
                       feedback: Optional[str] = None) -> str:
        """Генерирует итоговый отчет с использованием улучшенного структурированного промпта"""
        
        total_deps = len(compliance_results)
        compliant_deps = sum(1 for v in compliance_results.values() if v['compliant'])
        non_compliant_deps = total_deps - compliant_deps
        
        issues = []
        for package, info in compliance_results.items():
            if not info['compliant']:
                issues.append(f"- {package}: {info['license']} ({info['reason']})")
        
        prompt = PromptTemplates.report_generation(
            repo_url=repository_url,
            total=total_deps,
            compliant=compliant_deps,
            non_compliant=non_compliant_deps,
            issues=issues,
            feedback=feedback
        )
        
        report = self.llm_client.generate(prompt)
        return report


class FactCheckerAgent(BaseAgent):
    """Улучшенный агент-верификатор с программной проверкой фактов + LLM для качества языка"""
    
    def __init__(self, llm_client: LLMClient):
        super().__init__(AgentRole.FACT_CHECKER, llm_client)
    
    def verify_report(self, 
                     report: str,
                     compliance_results: Dict[str, Dict]) -> Tuple[bool, Optional[str]]:
        """Комплексная верификация отчета: программная проверка фактов + LLM для качества"""
        
        programmatic_result = self._verify_programmatically(report, compliance_results)
        
        if not programmatic_result.is_valid:
            error_message = "ПРОГРАММНАЯ ВЕРИФИКАЦИЯ - ОШИБКИ:\n"
            if programmatic_result.errors:
                error_message += "\nКритические ошибки:\n" + "\n".join(f"• {e}" for e in programmatic_result.errors)
            if programmatic_result.warnings:
                error_message += "\n\nПредупреждения:\n" + "\n".join(f"• {w}" for w in programmatic_result.warnings)
            return False, error_message
        
        llm_result = self._verify_with_llm(report, compliance_results)
        
        return llm_result
    
    def _verify_programmatically(self, report: str, compliance_results: Dict[str, Dict]) -> VerificationResult:
        """Программная верификация фактов в отчете"""
        result = VerificationResult(is_valid=True)
        
        total_actual = len(compliance_results)
        compliant_actual = sum(1 for v in compliance_results.values() if v['compliant'])
        non_compliant_actual = total_actual - compliant_actual
        
        total_match = re.search(r'(\d+)\s*зависимост', report)
        compliant_match = re.search(r'(\d+)\s*соответств', report)
        
        if total_match:
            total_reported = int(total_match.group(1))
            if total_reported != total_actual:
                result.is_valid = False
                result.errors.append(
                    f"Неверное общее количество зависимостей: указано {total_reported}, должно быть {total_actual}"
                )
        else:
            result.warnings.append("Не найдено общее количество зависимостей в отчете")
        
        if compliant_match:
            compliant_reported = int(compliant_match.group(1))
            if compliant_reported != compliant_actual:
                result.is_valid = False
                result.errors.append(
                    f"Неверное количество соответствующих зависимостей: указано {compliant_reported}, должно быть {compliant_actual}"
                )
        
        has_compliant_verdict = "СООТВЕТСТВУЕТ требованиям" in report
        has_non_compliant_verdict = "НЕ СООТВЕТСТВУЕТ требованиям" in report
        
        if non_compliant_actual > 0:
            if has_compliant_verdict and not has_non_compliant_verdict:
                result.is_valid = False
                result.errors.append(
                    f"Неверный вывод: проект помечен как соответствующий, но есть {non_compliant_actual} несоответствующих зависимостей"
                )
        else:
            if has_non_compliant_verdict:
                result.is_valid = False
                result.errors.append(
                    "Неверный вывод: проект помечен как НЕ соответствующий, но все зависимости соответствуют"
                )
        
        non_compliant_packages = {k: v for k, v in compliance_results.items() if not v['compliant']}
        
        for package in non_compliant_packages:
            if package not in report:
                result.warnings.append(f"Проблемная зависимость '{package}' не упомянута в отчете")
        
        required_sections = [
            "ВЫВОД О СООТВЕТСТВИИ",
            "СТАТИСТИКА",
            "ПРОБЛЕМНЫЕ ЗАВИСИМОСТИ",
            "РЕКОМЕНДАЦИ"
        ]
        
        for section in required_sections:
            if section not in report:
                result.warnings.append(f"Отсутствует обязательный раздел: {section}")
        
        bad_phrases = ["пересдавать", "передавать на проверку", "доходить до соответствия"]
        for phrase in bad_phrases:
            if phrase in report.lower():
                result.warnings.append(f"Найдена неестественная фраза: '{phrase}'")
        
        return result
    
    def _verify_with_llm(self, report: str, compliance_results: Dict[str, Dict]) -> Tuple[bool, Optional[str]]:
        """LLM верификация качества языка и полноты отчета"""
        
        prompt = PromptTemplates.fact_verification(report, compliance_results)

        verification_result = self.llm_client.generate(prompt)
        
        if verification_result.strip().upper() == "OK":
            return True, None
        elif "ОШИБКА" in verification_result or "ERROR" in verification_result:
            return False, verification_result
        else:
            if any(word in verification_result.lower() for word in ['ошибка', 'неверно', 'несоответствие', 'incorrect', 'wrong']):
                return False, verification_result
            return True, None


class OrchestratorAgent(BaseAgent):
    """Агент-оркестратор с поддержкой параллельной обработки"""
    
    def __init__(self, 
                 llm_client: LLMClient,
                 github_token: Optional[str] = None,
                 max_verification_attempts: int = 3):
        super().__init__(AgentRole.ORCHESTRATOR, llm_client)
        self.code_analyzer = CodeAnalyzerAgent(github_token, llm_client)
        self.dependency_extractor = DependencyExtractorAgent(llm_client)
        self.license_researcher = LicenseResearcherAgent(llm_client)
        self.legal_analyst = LegalAnalystAgent(llm_client)
        self.report_generator = ReportGeneratorAgent(llm_client)
        self.fact_checker = FactCheckerAgent(llm_client)
        self.max_verification_attempts = max_verification_attempts
    
    def analyze_repository(self, repo_url: str) -> Dict:
        """Главная функция: выполняет полный цикл анализа репозитория"""
        
        log = []
        log.append("🚀 Начало анализа репозитория...")
        
        log.append("\n📂 Шаг 1: Анализ репозитория и поиск файлов с зависимостями...")
        repo_data = self.code_analyzer.analyze_repository(repo_url)
        
        if 'error' in repo_data:
            return {'success': False, 'error': repo_data['error'], 'log': log}
        
        if not repo_data['dependency_files']:
            return {
                'success': False, 
                'error': 'Файлы с зависимостями не найдены в репозитории',
                'log': log
            }
        
        log.append(f"✅ Найдено уникальных файлов с зависимостями: {len(repo_data['dependency_files'])}")
        
        files_by_type = {}
        for file in repo_data['dependency_files']:
            file_type = file['type']
            if file_type not in files_by_type:
                files_by_type[file_type] = []
            files_by_type[file_type].append(file)
        
        for file_type, files in sorted(files_by_type.items()):
            type_emoji = {
                'python': '🐍',
                'nodejs': '📦',
                'java': '☕',
                'dotnet': '🔷',
                'ruby': '💎',
                'php': '🐘',
                'go': '🔹',
                'rust': '🦀',
                'swift': '🍎',
                'dart': '🎯'
            }.get(file_type, '📄')
            
            log.append(f"   {type_emoji} {file_type.upper()}:")
            for file in files:
                log.append(f"      - {file['path']}")
        
        log.append("\n📦 Шаг 2: Извлечение списка зависимостей...")
        dependencies = self.dependency_extractor.extract_dependencies(repo_data['dependency_files'])
        log.append(f"✅ Извлечено зависимостей: {len(dependencies)}")
        
        if not dependencies:
            return {
                'success': False,
                'error': 'Не удалось извлечь зависимости из найденных файлов',
                'log': log
            }
        
        log.append("\n🔍 Шаг 3: Исследование лицензий для каждой зависимости...")
        licenses = self.license_researcher.research_licenses(dependencies)
        log.append(f"✅ Лицензии определены для всех зависимостей")
        
        stats = self.license_researcher.get_stats()
        total_api_calls = sum(stats.values())
        if total_api_calls > 0:
            log.append(f"   📊 Источники данных о лицензиях:")
            if stats['pypi'] > 0:
                log.append(f"      - PyPI API (Python): {stats['pypi']}")
            if stats['npm'] > 0:
                log.append(f"      - npm registry (Node.js): {stats['npm']}")
            if stats['nuget'] > 0:
                log.append(f"      - NuGet API (.NET/C#): {stats['nuget']}")
            if stats['crates'] > 0:
                log.append(f"      - crates.io (Rust): {stats['crates']}")
            if stats['rubygems'] > 0:
                log.append(f"      - RubyGems (Ruby): {stats['rubygems']}")
            if stats['llm'] > 0:
                log.append(f"      - LLM (fallback): {stats['llm']}")
        
        if self.license_researcher.rate_limit_hit:
            log.append(f"   ⚠️ LLM Rate limit был достигнут. Некоторые лицензии могут быть помечены как 'Unknown'.")
            log.append(f"   💡 Рекомендация: подождите несколько минут или используйте другой API ключ.")
        
        log.append("\n⚖️ Шаг 4: Юридический анализ соответствия лицензий...")
        compliance_results = self.legal_analyst.analyze_compliance(licenses)
        
        compliant_count = sum(1 for v in compliance_results.values() if v['compliant'])
        non_compliant_count = len(compliance_results) - compliant_count
        log.append(f"✅ Анализ завершен: {compliant_count} соответствуют, {non_compliant_count} не соответствуют")
        
        log.append("\n📝 Шаг 5: Генерация отчета с циклом верификации...")
        
        final_report = None
        feedback = None
        
        for attempt in range(1, self.max_verification_attempts + 1):
            log.append(f"\n   Попытка генерации отчета #{attempt}...")
            
            report = self.report_generator.generate_report(
                repo_url,
                compliance_results,
                feedback
            )
            
            log.append("Отчет сгенерирован")
            log.append("\n    Верификация отчета агентом-проверки фактов...")
            
            is_valid, verification_feedback = self.fact_checker.verify_report(
                report,
                compliance_results
            )
            
            if is_valid:
                log.append("Верификация пройдена! Все факты в отчете корректны.")
                final_report = report
                break
            else:
                log.append(f"Верификация не пройдена. Найдены ошибки:")
                log.append(f"   {verification_feedback[:200]}...")
                feedback = verification_feedback
                
                if attempt == self.max_verification_attempts:
                    log.append(f"\n  Достигнут лимит попыток ({self.max_verification_attempts})")
                    final_report = report  
        
        log.append("\n✨ Анализ завершен!")
        
        result = {
            'success': True,
            'repository_url': repo_url,
            'compliance_results': compliance_results,
            'report': final_report,
            'log': log,
            'stats': {
                'total_dependencies': len(compliance_results),
                'compliant': compliant_count,
                'non_compliant': non_compliant_count
            }
        }
        
        if 'rate_limit_info' in repo_data:
            result['rate_limit_info'] = repo_data['rate_limit_info']
        
        return result

