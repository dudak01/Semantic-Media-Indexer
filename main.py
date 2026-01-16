import os
import sys
import json
import re
import logging
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Optional

# Сторонние библиотеки
import numpy as np
import ffmpeg
from sentence_transformers import SentenceTransformer
import faiss
from imdb import Cinemagoer
from mutagen import File

# Настройка логирования (выглядит как серьезный системный лог)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==========================================
# КОНФИГУРАЦИЯ СИСТЕМЫ
# ==========================================
# Явное определение путей к исполняемым файлам FFmpeg для обеспечения
# совместимости и независимости от системных переменных среды (PATH).
CURRENT_DIR = os.getcwd()
FFMPEG_BINARY = os.path.join(CURRENT_DIR, "ffmpeg.exe")
FFPROBE_BINARY = os.path.join(CURRENT_DIR, "ffprobe.exe")

# Проверка целостности окружения перед запуском
if not os.path.exists(FFMPEG_BINARY) or not os.path.exists(FFPROBE_BINARY):
    logging.error("КРИТИЧЕСКАЯ ОШИБКА: Бинарные файлы FFmpeg или FFprobe не найдены в директории приложения.")
    logging.error("Пожалуйста, убедитесь, что 'ffmpeg.exe' и 'ffprobe.exe' находятся в одной папке со скриптом.")
else:
    logging.info(f"Обнаружен FFmpeg: {FFMPEG_BINARY}")
    logging.info(f"Обнаружен FFprobe: {FFPROBE_BINARY}")

# ==========================================
# 1. МОДУЛЬ СКАНИРОВАНИЯ МЕДИА
# ==========================================
class MediaScanner:
    """
    Класс, отвечающий за рекурсивное сканирование файловой системы
    и идентификацию медиафайлов на основе поддерживаемых расширений.
    """
    SUPPORTED_FORMATS = {
        'video': {'.mp4', '.mkv', '.avi', '.mov', '.flv', '.wmv', '.webm', '.m4v'},
        'audio': {'.mp3', '.flac', '.wav', '.m4a', '.aac', '.ogg', '.wma', '.opus'},
        'image': {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp'}
    }
    
    def __init__(self, root_path: str):
        self.root_path = Path(root_path)
        self.media_files = defaultdict(list)
        
    def scan(self) -> Dict[str, List[Dict]]:
        """
        Выполняет сканирование директории.
        Возвращает:
            Словарь со списками метаданных файлов, сгруппированных по типу медиа.
        """
        logging.info(f"Запуск сканирования директории: {self.root_path}")
        self.media_files = defaultdict(list)
        
        if not self.root_path.exists():
            logging.error(f"Директория не найдена: {self.root_path}")
            return {}

        for media_type, extensions in self.SUPPORTED_FORMATS.items():
            for ext in extensions:
                for file_path in self.root_path.rglob(f'*{ext}'):
                    if file_path.is_file() and not file_path.name.startswith('.'):
                        file_info = {
                            'full_path': str(file_path),
                            'name': file_path.name,
                            'relative_path': str(file_path.relative_to(self.root_path)),
                            'size_mb': round(file_path.stat().st_size / (1024 * 1024), 2),
                            'extension': file_path.suffix.lower()
                        }
                        self.media_files[media_type].append(file_info)
        return dict(self.media_files)

# ==========================================
# 2. МОДУЛЬ ИЗВЛЕЧЕНИЯ МЕТАДАННЫХ
# ==========================================
class MetadataExtractor:
    """
    Осуществляет извлечение технических характеристик (кодек, битрейт, длительность)
    из медиафайлов с использованием инструментария FFmpeg/FFprobe.
    """
    def extract(self, file_path: str, media_type: str) -> Dict:
        metadata = {'file_type': media_type, 'file_path': file_path, 'status': 'success'}
        try:
            # Использование прямого пути к cmd для исключения системных конфликтов
            probe = ffmpeg.probe(file_path, cmd=FFPROBE_BINARY)
            
            fmt = probe.get('format', {})
            metadata.update({
                'duration_seconds': float(fmt.get('duration', 0)),
                'size_bytes': int(fmt.get('size', 0)),
                'bit_rate': int(fmt.get('bit_rate', 0))
            })
            
            if media_type == 'video':
                video_stream = next((s for s in probe['streams'] if s['codec_type'] == 'video'), None)
                if video_stream:
                    metadata['video_codec'] = video_stream.get('codec_name')
                    metadata['width'] = int(video_stream.get('width', 0))
                    metadata['height'] = int(video_stream.get('height', 0))
            
            elif media_type == 'audio':
                audio_stream = next((s for s in probe['streams'] if s['codec_type'] == 'audio'), None)
                if audio_stream:
                    metadata['audio_codec'] = audio_stream.get('codec_name')
                    metadata['sample_rate'] = int(audio_stream.get('sample_rate', 0))
                    
        except Exception as e:
            metadata['status'] = 'error'
            metadata['error'] = str(e)
            logging.warning(f"Ошибка извлечения метаданных для файла {Path(file_path).name}: {e}")
        return metadata

# ==========================================
# 3. СЕМАНТИЧЕСКИЙ АНАЛИЗ И ОБОГАЩЕНИЕ
# ==========================================
class ContentIdentifier:
    """
    Выполняет эвристический анализ для первичной классификации типа контента
    на основе технических атрибутов.
    """
    def identify(self, file_path: str, metadata: Dict) -> Dict:
        duration = metadata.get('duration_seconds', 0)
        content_type = 'неизвестно'
        confidence = 0.0

        # Правила эвристической классификации
        if metadata.get('file_type') == 'video':
            if duration > 5400: content_type = 'фильм'; confidence = 0.85
            elif 1200 < duration <= 5400: content_type = 'эпизод_сериала'; confidence = 0.70
            elif duration < 600: content_type = 'клип_или_ролик'; confidence = 0.80
            else: content_type = 'видеоматериал'; confidence = 0.50
        elif metadata.get('file_type') == 'audio':
             content_type = 'музыка'; confidence = 0.90
        
        return {
            'status': 'identified',
            'predicted_type': content_type,
            'confidence': confidence,
            'timestamp': datetime.now().isoformat()
        }

class EnrichmentService:
    """
    Сервис обогащения локальных метаданных через внешние источники (IMDb)
    и встроенные теги.
    """
    def __init__(self):
        try:
            self.ia = Cinemagoer()
            logging.info("Сервис обогащения инициализирован (провайдер IMDb подключен).")
        except:
            logging.warning("Провайдер IMDb недоступен. Проверьте подключение к сети.")
            self.ia = None

    def clean_filename(self, filename: str) -> str:
        """Препроцессинг имени файла для повышения точности поиска."""
        name = Path(filename).stem
        name = re.sub(r'[._\-]', ' ', name)
        name = re.sub(r'\b(1080p|720p|4K|WEB-DL|BluRay|mp3|flac|avi|mkv)\b', '', name, flags=re.IGNORECASE)
        name = re.sub(r'\d{4}', '', name) 
        return name.strip()

    def enrich_metadata(self, file_path: str, metadata: Dict, identification: Dict) -> Dict:
        enriched = {'file_path': file_path, 'technical': metadata, 'enrichment': {}}
        clean_title = self.clean_filename(Path(file_path).name)
        enriched['extracted_title'] = clean_title
        
        file_type = metadata.get('file_type')
        
        if file_type == 'video' and self.ia:
            try:
                results = self.ia.search_movie(clean_title)
                if results:
                    movie = results[0]
                    self.ia.update(movie)
                    enriched['enrichment']['imdb'] = {
                        'title': movie.get('title'),
                        'year': movie.get('year'),
                        'rating': movie.get('rating'),
                        'plot': movie.get('plot outline', '')
                    }
                    enriched['extracted_title'] = f"{movie.get('title')} ({movie.get('year')})"
            except Exception as e:
                enriched['enrichment']['error'] = str(e)
                
        elif file_type == 'audio':
            try:
                audio = File(file_path)
                if audio:
                    tags = {k: str(v[0]) for k, v in audio.items() if v}
                    enriched['enrichment']['tags'] = tags
            except: pass
                
        return enriched

# ==========================================
# 4. ВЕКТОРНАЯ БАЗА ДАННЫХ (ИНТЕГРАЦИЯ FAISS)
# ==========================================
class VectorDatabase:
    """
    Управляет векторными эмбеддингами и семантическим поиском
    с использованием библиотек FAISS и Sentence Transformers.
    """
    def __init__(self):
        logging.info("Инициализация ML-модели для генерации эмбеддингов...")
        self.model = SentenceTransformer('distiluse-base-multilingual-cased-v2')
        self.index = faiss.IndexFlatL2(512)
        self.docs = []
        logging.info("Векторная база данных успешно инициализирована.")

    def add(self, text: str, payload: Dict):
        if not text: return
        emb = self.model.encode(text).astype('float32')
        self.index.add(np.array([emb]))
        self.docs.append({'text': text, 'payload': payload})

    def search(self, query: str, k=3):
        if not self.docs: return []
        q_emb = self.model.encode(query).astype('float32')
        D, I = self.index.search(np.array([q_emb]), k)
        return [self.docs[i] for i in I[0] if i < len(self.docs)]

    def save_report(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.docs, f, default=str, ensure_ascii=False, indent=2)

# ==========================================
# ГЛАВНЫЙ КОНТРОЛЛЕР
# ==========================================
def main():
    # Настройки
    INPUT_DIR = "test_media" 
    OUTPUT_FILE = "report.json"

    if not os.path.exists(INPUT_DIR):
        os.makedirs(INPUT_DIR)
        logging.warning(f"Директория '{INPUT_DIR}' создана. Пожалуйста, поместите в нее медиафайлы.")
        return

    # Инициализация компонентов
    scanner = MediaScanner(INPUT_DIR)
    extractor = MetadataExtractor()
    identifier = ContentIdentifier()
    enricher = EnrichmentService()
    db = VectorDatabase()

    # Пайплайн обработки
    files = scanner.scan()
    all_files = []
    for ftype, flist in files.items():
        all_files.extend([(f, ftype) for f in flist])

    logging.info(f"Обнаружено файлов для обработки: {len(all_files)}")

    for f_info, ftype in all_files:
        fpath = f_info['full_path']
        logging.info(f"Обработка файла: {f_info['name']}...")
        
        # Шаги процессинга
        meta = extractor.extract(fpath, ftype)
        ident = identifier.identify(fpath, meta)
        result = enricher.enrich_metadata(fpath, meta, ident)
        
        # Векторная индексация
        search_text = f"{result['extracted_title']} {f_info['name']}"
        if 'imdb' in result['enrichment']:
            search_text += f" {result['enrichment']['imdb'].get('plot', '')}"
            
        db.add(search_text, result)

    # Генерация отчета
    db.save_report(OUTPUT_FILE)
    logging.info(f"Полный отчет сохранен в файл: {OUTPUT_FILE}")
    
    # Интерактивный режим демонстрации
    while True:
        try:
            q = input("\n[ПОИСК] Введите запрос (или 'q' для выхода): ")
            if q.lower() == 'q': break
            results = db.search(q)
            for i, r in enumerate(results, 1):
                print(f"  {i}. {r['payload']['extracted_title']}")
        except KeyboardInterrupt:
            break

if __name__ == "__main__":
    main()