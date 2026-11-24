"""Centralized Qt Stylesheet (QSS) for StockPixel AI.

Clean, professional Windows desktop styling inspired by modern creative suites.
"""

from stockpixel.config import (
    COLOR_BACKGROUND,
    COLOR_BORDER,
    COLOR_BORDER_FOCUS,
    COLOR_ERROR,
    COLOR_PRIMARY,
    COLOR_PRIMARY_HOVER,
    COLOR_PRIMARY_PRESSED,
    COLOR_SUCCESS,
    COLOR_SURFACE,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
)

# Dedicated stylesheet for popup context menus (right-click on the image queue).
# Without this, QMenu inherits the transparent QWidget background and renders with
# an unreadable / mismatched native color combination.
CONTEXT_MENU_STYLESHEET = f"""
QMenu {{
    background-color: {COLOR_SURFACE};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
    padding: 6px 0px;
}}
QMenu::item {{
    background-color: transparent;
    color: {COLOR_TEXT_PRIMARY};
    padding: 9px 28px 9px 16px;
}}
QMenu::item:selected {{
    background-color: #E0F2FE;
    color: {COLOR_TEXT_PRIMARY};
}}
QMenu::item:disabled {{
    color: #94A3B8;
}}
QMenu::separator {{
    height: 1px;
    background-color: {COLOR_BORDER};
    margin: 4px 8px;
}}
"""

APPLICATION_STYLESHEET = f"""
/* Global Reset and Typography */
QWidget {{
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, 'Roboto', sans-serif;
    font-size: 13px;
    color: {COLOR_TEXT_PRIMARY};
    background-color: transparent;
}}

QMainWindow, QDialog {{
    background-color: {COLOR_BACKGROUND};
}}

/* Card / Surface Containers */
QFrame#cardFrame {{
    background-color: {COLOR_SURFACE};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
}}

/* Header Styling */
QLabel#headerTitle {{
    font-size: 20px;
    font-weight: 700;
    color: {COLOR_TEXT_PRIMARY};
}}

QLabel#headerSubtitle {{
    font-size: 12px;
    font-weight: 500;
    color: {COLOR_TEXT_SECONDARY};
}}

QLabel#sectionTitle {{
    font-size: 14px;
    font-weight: 600;
    color: {COLOR_TEXT_PRIMARY};
    padding-bottom: 4px;
}}

QLabel#labelSecondary {{
    font-size: 12px;
    color: {COLOR_TEXT_SECONDARY};
}}

/* Standard Input & Controls */
QComboBox, QLineEdit {{
    background-color: {COLOR_SURFACE};
    border: 1px solid {COLOR_BORDER};
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 18px;
    selection-background-color: {COLOR_PRIMARY};
    selection-color: #FFFFFF;
}}

QComboBox:hover, QLineEdit:hover {{
    border-color: #CBD5E1;
}}

QComboBox:focus, QLineEdit:focus {{
    border: 1px solid {COLOR_BORDER_FOCUS};
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border-left: none;
}}

QComboBox QAbstractItemView {{
    background-color: {COLOR_SURFACE};
    border: 1px solid {COLOR_BORDER};
    selection-background-color: #E0F2FE;
    selection-color: {COLOR_TEXT_PRIMARY};
    outline: 0px;
    padding: 4px;
}}

/* Buttons */
QPushButton {{
    background-color: {COLOR_SURFACE};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 6px;
    padding: 7px 10px;
    font-weight: 600;
    min-height: 18px;
}}

QPushButton:hover {{
    background-color: #F8FAFC;
    border-color: #CBD5E1;
}}

QPushButton:pressed {{
    background-color: #F1F5F9;
}}

QPushButton:disabled {{
    background-color: #F8FAFC;
    color: #94A3B8;
    border-color: #E2E8F0;
}}

/* Action bar keeps all ten labels fully visible on two rows */
QWidget#actionBar QPushButton {{
    font-size: 12px;
    padding: 6px 8px;
}}

/* Primary Action Button */
QPushButton#primaryButton {{
    background-color: {COLOR_PRIMARY};
    color: #FFFFFF;
    border: none;
    font-weight: 600;
}}

QPushButton#primaryButton:hover {{
    background-color: {COLOR_PRIMARY_HOVER};
}}

QPushButton#primaryButton:pressed {{
    background-color: {COLOR_PRIMARY_PRESSED};
}}

QPushButton#primaryButton:disabled {{
    background-color: #93C5FD;
    color: #FFFFFF;
}}

/* Stop / Danger Action Button */
QPushButton#dangerButton {{
    background-color: {COLOR_ERROR};
    color: #FFFFFF;
    border: none;
    font-weight: 600;
}}

QPushButton#dangerButton:hover {{
    background-color: #B91C1C;
}}

QPushButton#dangerButton:pressed {{
    background-color: #991B1B;
}}

QPushButton#dangerButton:disabled {{
    background-color: #FCA5A5;
    color: #FFFFFF;
}}

/* Table Widget (Image Queue) */
QTableWidget {{
    background-color: {COLOR_SURFACE};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
    gridline-color: #F1F5F9;
    selection-background-color: #E0F2FE;
    selection-color: {COLOR_TEXT_PRIMARY};
    outline: none;
}}

QHeaderView::section {{
    background-color: #F8FAFC;
    color: {COLOR_TEXT_SECONDARY};
    font-weight: 600;
    font-size: 12px;
    border: none;
    border-bottom: 1px solid {COLOR_BORDER};
    padding: 8px 12px;
}}

QTableWidget::item {{
    padding: 6px 10px;
    border-bottom: 1px solid #F1F5F9;
}}

QTableWidget::item:selected {{
    background-color: #E0F2FE;
    color: {COLOR_TEXT_PRIMARY};
}}

/* Progress Bar */
QProgressBar {{
    background-color: #E2E8F0;
    border: none;
    border-radius: 4px;
    height: 8px;
    text-align: right;
}}

QProgressBar::chunk {{
    background-color: {COLOR_PRIMARY};
    border-radius: 4px;
}}

/* Scrollbars */
QScrollBar:vertical {{
    border: none;
    background: #F1F5F9;
    width: 8px;
    margin: 0px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical {{
    background: #CBD5E1;
    min-height: 24px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical:hover {{
    background: #94A3B8;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QScrollBar:horizontal {{
    border: none;
    background: #F1F5F9;
    height: 8px;
    margin: 0px;
    border-radius: 4px;
}}

QScrollBar::handle:horizontal {{
    background: #CBD5E1;
    min-width: 24px;
    border-radius: 4px;
}}

QScrollBar::handle:horizontal:hover {{
    background: #94A3B8;
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}

/* Right-click context menus */
{CONTEXT_MENU_STYLESHEET}
"""
