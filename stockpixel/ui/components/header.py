"""Application Header component with title, subtitle, and branding."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from stockpixel.config import APP_NAME, APP_SUBTITLE, APP_VERSION, COLOR_PRIMARY


class HeaderWidget(QWidget):
    """Header widget displaying application identity, version, and offline status badge."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        # Branding icon badge
        icon_label = QLabel(self)
        icon_pixmap = self._create_brand_icon()
        icon_label.setPixmap(icon_pixmap)
        layout.addWidget(icon_label)

        # Title & Subtitle block
        text_layout = QVBoxLayout()
        text_layout.setSpacing(2)

        title_label = QLabel(APP_NAME, self)
        title_label.setObjectName("headerTitle")

        subtitle_label = QLabel(f"{APP_SUBTITLE} • v{APP_VERSION}", self)
        subtitle_label.setObjectName("headerSubtitle")

        # Subtle attribution: small and low-contrast so it never competes with
        # the application title or the primary actions.
        credit_label = QLabel("Developed by sarkerCode", self)
        credit_label.setStyleSheet("font-size: 10px; color: #94A3B8;")

        text_layout.addWidget(title_label)
        text_layout.addWidget(subtitle_label)
        text_layout.addWidget(credit_label)
        layout.addLayout(text_layout)

        layout.addStretch()

        # Offline CPU Mode Badge
        badge_label = QLabel("⚡ 100% Offline • CPU Inference", self)
        badge_label.setStyleSheet(
            """
            QLabel {
                background-color: #E0F2FE;
                color: #0369A1;
                font-size: 11px;
                font-weight: 600;
                padding: 4px 10px;
                border-radius: 12px;
                border: 1px solid #BAE6FD;
            }
            """
        )
        layout.addWidget(badge_label)

    @staticmethod
    def _create_brand_icon() -> QPixmap:
        """Draws a clean vector-style application icon pixmap."""
        size = 36
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)

        # Rounded rectangle background
        painter.setBrush(QColor(COLOR_PRIMARY))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(0, 0, size, size, 8, 8)

        # Pixel Grid / Spar Sparkle icon
        painter.setPen(QColor("#FFFFFF"))
        font = QFont("Segoe UI", 16, QFont.Bold)
        painter.setFont(font)
        painter.drawText(pixmap.rect(), Qt.AlignCenter, "PX")
        painter.end()

        return pixmap
