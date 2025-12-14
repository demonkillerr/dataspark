"""
Text Cleaning Utilities Module

This module provides text cleaning and normalization functions
for preprocessing raw text data before LLM fine-tuning.
"""

import re
import logging
from typing import Optional, List, Callable

logger = logging.getLogger(__name__)


class TextCleaner:
    """
    Text cleaning utility class with configurable cleaning steps.
    
    Provides both individual cleaning functions and a pipeline
    for combining multiple cleaning operations.
    """
    
    # Common patterns
    URL_PATTERN = re.compile(
        r'https?://\S+|www\.\S+',
        re.IGNORECASE
    )
    
    EMAIL_PATTERN = re.compile(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    )
    
    HTML_TAG_PATTERN = re.compile(r'<[^>]+>')
    
    WHITESPACE_PATTERN = re.compile(r'\s+')
    
    # Unicode replacements
    UNICODE_REPLACEMENTS = {
        '\u2018': "'",  # Left single quote
        '\u2019': "'",  # Right single quote
        '\u201c': '"',  # Left double quote
        '\u201d': '"',  # Right double quote
        '\u2014': '-',  # Em dash
        '\u2013': '-',  # En dash
        '\u2026': '...',  # Ellipsis
        '\u00a0': ' ',  # Non-breaking space
        '\u200b': '',   # Zero-width space
        '\ufeff': '',   # BOM
    }
    
    def __init__(self):
        """Initialize the text cleaner."""
        self.cleaning_steps: List[Callable[[str], str]] = []
    
    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """
        Normalize whitespace by replacing multiple spaces/newlines with single space.
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized whitespace
        """
        if not text:
            return text
        
        # Replace multiple whitespace with single space
        text = TextCleaner.WHITESPACE_PATTERN.sub(' ', text)
        return text.strip()
    
    @staticmethod
    def normalize_unicode(text: str) -> str:
        """
        Replace common Unicode characters with ASCII equivalents.
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized Unicode characters
        """
        if not text:
            return text
        
        for unicode_char, replacement in TextCleaner.UNICODE_REPLACEMENTS.items():
            text = text.replace(unicode_char, replacement)
        
        return text
    
    @staticmethod
    def fix_encoding(text: str) -> str:
        """
        Fix common encoding issues using ftfy if available.
        
        Args:
            text: Input text
            
        Returns:
            Text with fixed encoding
        """
        if not text:
            return text
        
        try:
            import ftfy
            return ftfy.fix_text(text)
        except ImportError:
            logger.warning("ftfy not installed, skipping encoding fix")
            return text
    
    @staticmethod
    def remove_urls(text: str) -> str:
        """
        Remove URLs from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with URLs removed
        """
        if not text:
            return text
        
        return TextCleaner.URL_PATTERN.sub('', text)
    
    @staticmethod
    def remove_emails(text: str) -> str:
        """
        Remove email addresses from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with emails removed
        """
        if not text:
            return text
        
        return TextCleaner.EMAIL_PATTERN.sub('', text)
    
    @staticmethod
    def strip_html(text: str) -> str:
        """
        Remove HTML tags from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with HTML tags removed
        """
        if not text:
            return text
        
        # Remove HTML tags
        text = TextCleaner.HTML_TAG_PATTERN.sub(' ', text)
        
        # Decode common HTML entities
        html_entities = {
            '&nbsp;': ' ',
            '&amp;': '&',
            '&lt;': '<',
            '&gt;': '>',
            '&quot;': '"',
            '&#39;': "'",
            '&apos;': "'",
        }
        
        for entity, replacement in html_entities.items():
            text = text.replace(entity, replacement)
        
        return text
    
    @staticmethod
    def remove_control_characters(text: str) -> str:
        """
        Remove control characters from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with control characters removed
        """
        if not text:
            return text
        
        # Keep newlines, tabs, and standard printable chars
        return ''.join(
            char for char in text
            if char in '\n\t\r' or (ord(char) >= 32 and ord(char) != 127)
        )
    
    @staticmethod
    def normalize_newlines(text: str) -> str:
        """
        Normalize line endings to Unix-style.
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized line endings
        """
        if not text:
            return text
        
        # Replace Windows and old Mac line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # Remove excessive blank lines (more than 2 consecutive)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text
    
    @staticmethod
    def remove_special_tokens(text: str) -> str:
        """
        Remove common special tokens that may interfere with training.
        
        Args:
            text: Input text
            
        Returns:
            Text with special tokens removed
        """
        if not text:
            return text
        
        # Common tokens to remove
        tokens_to_remove = [
            '<|endoftext|>',
            '<|startoftext|>',
            '<|pad|>',
            '[PAD]',
            '[CLS]',
            '[SEP]',
            '[MASK]',
            '[UNK]',
        ]
        
        for token in tokens_to_remove:
            text = text.replace(token, '')
        
        return text
    
    def add_step(self, step: Callable[[str], str]) -> 'TextCleaner':
        """
        Add a cleaning step to the pipeline.
        
        Args:
            step: Cleaning function to add
            
        Returns:
            Self for chaining
        """
        self.cleaning_steps.append(step)
        return self
    
    def clean(self, text: str) -> str:
        """
        Apply all configured cleaning steps to text.
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        if not text:
            return text
        
        for step in self.cleaning_steps:
            text = step(text)
        
        return text
    
    @classmethod
    def create_default_cleaner(cls) -> 'TextCleaner':
        """
        Create a TextCleaner with default cleaning steps.
        
        Returns:
            Configured TextCleaner instance
        """
        cleaner = cls()
        cleaner.add_step(cls.fix_encoding)
        cleaner.add_step(cls.normalize_unicode)
        cleaner.add_step(cls.strip_html)
        cleaner.add_step(cls.remove_control_characters)
        cleaner.add_step(cls.normalize_newlines)
        cleaner.add_step(cls.normalize_whitespace)
        return cleaner


def clean_text_for_training(
    text: str,
    normalize_whitespace: bool = True,
    fix_unicode: bool = True,
    remove_urls: bool = False,
    remove_emails: bool = False,
    strip_html: bool = True,
) -> str:
    """
    Clean text for LLM training with configurable options.
    
    Args:
        text: Input text to clean
        normalize_whitespace: Whether to normalize whitespace
        fix_unicode: Whether to fix Unicode issues
        remove_urls: Whether to remove URLs
        remove_emails: Whether to remove email addresses
        strip_html: Whether to strip HTML tags
        
    Returns:
        Cleaned text
    """
    if not text:
        return text
    
    cleaner = TextCleaner()
    
    if fix_unicode:
        cleaner.add_step(TextCleaner.fix_encoding)
        cleaner.add_step(TextCleaner.normalize_unicode)
    
    if strip_html:
        cleaner.add_step(TextCleaner.strip_html)
    
    if remove_urls:
        cleaner.add_step(TextCleaner.remove_urls)
    
    if remove_emails:
        cleaner.add_step(TextCleaner.remove_emails)
    
    cleaner.add_step(TextCleaner.remove_control_characters)
    cleaner.add_step(TextCleaner.remove_special_tokens)
    
    if normalize_whitespace:
        cleaner.add_step(TextCleaner.normalize_newlines)
        cleaner.add_step(TextCleaner.normalize_whitespace)
    
    return cleaner.clean(text)


def compute_text_hash(text: str) -> str:
    """
    Compute a hash of the text for deduplication.
    
    Args:
        text: Input text
        
    Returns:
        SHA-256 hash of the text
    """
    import hashlib
    
    if not text:
        return ""
    
    # Normalize text before hashing
    normalized = text.lower().strip()
    normalized = TextCleaner.normalize_whitespace(normalized)
    
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def detect_language(text: str) -> Optional[str]:
    """
    Detect the language of the text.
    
    Args:
        text: Input text
        
    Returns:
        Language code (e.g., 'en') or None if detection fails
    """
    try:
        from langdetect import detect, LangDetectException
        
        if not text or len(text) < 20:
            return None
        
        return detect(text)
    except (ImportError, LangDetectException):
        return None


def is_quality_text(
    text: str,
    min_length: int = 50,
    max_length: int = 10000,
    min_words: int = 10,
    max_repetition_ratio: float = 0.3
) -> bool:
    """
    Check if text meets quality criteria for training.
    
    Args:
        text: Input text
        min_length: Minimum character length
        max_length: Maximum character length
        min_words: Minimum word count
        max_repetition_ratio: Maximum ratio of repeated words
        
    Returns:
        True if text meets quality criteria
    """
    if not text:
        return False
    
    # Length check
    if len(text) < min_length or len(text) > max_length:
        return False
    
    # Word count check
    words = text.split()
    if len(words) < min_words:
        return False
    
    # Repetition check
    unique_words = set(w.lower() for w in words)
    repetition_ratio = 1 - (len(unique_words) / len(words))
    if repetition_ratio > max_repetition_ratio:
        return False
    
    return True
