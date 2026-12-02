# pyright: reportAttributeAccessIssue=false
# pyright: reportWildcardImportFromLibrary=false

import argparse
import copy
import csv
import itertools
import math
import os
import queue
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import cv2 as cv
import mediapipe as mp
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageTk

from model.keypoint_classifier.keypoint_classifier import KeyPointClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Các đường dẫn model, nhãn, dữ liệu thu thập và tài nguyên giao diện.
LABELS_PATH = os.path.join(
    BASE_DIR, "model", "keypoint_classifier", "keypoint_classifier_label.csv"
)
KEYPOINT_CSV_PATH = os.path.join(
    BASE_DIR, "model", "keypoint_classifier", "keypoint.csv"
)
MODEL_PATH = os.path.join(
    BASE_DIR, "model", "keypoint_classifier", "keypoint_classifier.tflite"
)
LOGO_PATH = os.path.join(BASE_DIR, "images", "logo.png")
SIGN_CHART_LIGHT_PATH = os.path.join(BASE_DIR, "images", "signstpb.png")
SIGN_CHART_FALLBACK_PATH = os.path.join(BASE_DIR, "images", "signstpw.png")

APP_TITLE = "CHƯƠNG TRÌNH NHẬN DIỆN CỬ CHỈ TAY CỦA NGƯỜI KHUYẾT TẬT"
WINDOW_TITLE = "Nhận diện cử chỉ tay"


def load_local_env():
    """Load local KEY=VALUE settings without overriding existing environment values."""
    env_path = os.path.join(BASE_DIR, ".env")
    try:
        with open(env_path, encoding="utf-8") as env_file:
            for line in env_file:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, value = line.split("=", 1)
                name = name.strip()
                value = value.strip().strip("\"'")
                if name and name not in os.environ:
                    os.environ[name] = value
    except FileNotFoundError:
        return


load_local_env()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")

THEME = {
    "bg": "#F8F9FB",
    "surface": "#FFFFFF",
    "surface_alt": "#F9FAFB",
    "viewport_bg": "#111827",
    "border": "#E5E7EB",
    "shadow": "#EFF1F5",
    "text": "#1F2937",
    "text_muted": "#6B7280",
    "accent": "#0095F6",
    "accent_hover": "#1877F2",
    "green": "#16A34A",
    "green_soft": "#DCFCE7",
    "ig_pink": "#E1306C",
    "ig_pink_soft": "#FDF2F8",
    "ig_amber_soft": "#FEF3C7",
    "ig_amber": "#B45309",
    "btn_secondary": "#F3F4F6",
    "btn_secondary_hover": "#E5E7EB",
    "btn_danger": "#FEE2E2",
    "btn_danger_hover": "#FECACA",
    "btn_danger_fg": "#DC2626",
}

IG_GRADIENT_STOPS = [
    (245, 133, 41),   # #F58529
    (221, 42, 123),   # #DD2A7B
    (129, 52, 175),   # #8134AF
    (81, 91, 212),    # #515BD4
]

mp_drawing = mp.solutions.drawing_utils
LANDMARK_STYLE = mp_drawing.DrawingSpec(color=(123, 42, 221), thickness=2, circle_radius=3)
CONNECTION_STYLE = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2)


def translate_sentence_with_gemini(text):
    """Restore Vietnamese diacritics and sentence wording with Gemini."""
    # Gọi API chỉ khi người dùng yêu cầu hoàn thiện câu; API key đọc từ biến môi trường.
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Chưa tìm thấy GEMINI_API_KEY. Hãy kiểm tra tệp SignAI/.env."
        )

    prompt = (
        "Khôi phục dấu tiếng Việt và chỉnh nội dung sau thành câu tiếng Việt tự nhiên, "
        "có nghĩa. Nội dung được ghép từ chữ nhận dạng bằng cử chỉ nên có thể thiếu "
        "dấu hoặc sai một vài chữ. Giữ sát ý định, không thêm thông tin. Chỉ trả về "
        "câu đã chỉnh sửa, không giải thích.\n\n"
        f"Nội dung: <text>{text}</text>"
    )
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    response = requests.post(
        endpoint,
        headers={"x-goog-api-key": api_key},
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=45,
    )
    response.raise_for_status()

    candidates = response.json().get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini không trả về câu kết quả.")
    parts = candidates[0].get("content", {}).get("parts", [])
    result = "\n".join(part.get("text", "") for part in parts).strip()
    if not result:
        raise RuntimeError("Gemini trả về kết quả trống.")
    return result


def load_vietnamese_font(size=28):
    """Load a TrueType font capable of rendering Vietnamese diacritics."""
    font_candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/seguisb.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
    ]
    for font_path in font_candidates:
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            continue
    return ImageFont.load_default()


RESULT_FONT = load_vietnamese_font(28)


def get_args():
    """Parse camera and MediaPipe runtime arguments."""
    # Các tham số có thể truyền khi chạy app để chọn camera, kích thước và ngưỡng nhận diện.
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", help="cap width", type=int, default=1280)
    parser.add_argument("--height", help="cap height", type=int, default=720)
    parser.add_argument("--use_static_image_mode", action="store_true")
    parser.add_argument(
        "--min_detection_confidence",
        help="min_detection_confidence",
        type=float,
        default=0.4,
    )
    parser.add_argument(
        "--min_tracking_confidence",
        help="min_tracking_confidence",
        type=float,
        default=0.5,
    )
    return parser.parse_args()


def calc_landmark_list(image, landmarks):
    """Convert normalized MediaPipe landmarks to pixel coordinates."""
    # MediaPipe trả tọa độ tương đối 0..1; đổi sang tọa độ pixel của khung hình.
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []

    for landmark in landmarks.landmark:
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point.append([landmark_x, landmark_y])

    return landmark_point


def pre_process_landmark(landmark_list):
    """Normalize landmark coordinates relative to wrist and max absolute scale."""
    temp_landmark_list = copy.deepcopy(landmark_list)
    # Dời gốc tọa độ về cổ tay để giảm ảnh hưởng vị trí bàn tay trong khung hình.
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]
        temp_landmark_list[index][0] -= base_x
        temp_landmark_list[index][1] -= base_y

    # Làm phẳng 21 cặp tọa độ thành 42 đặc trưng và chuẩn hóa về khoảng gần [-1, 1].
    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))
    max_value = max(list(map(abs, temp_landmark_list))) or 1.0
    return [n / max_value for n in temp_landmark_list]


def logging_csv(number, mode, landmark_list, times_captured):
    """Append keypoint sample to CSV when in collection mode."""
    # Chỉ ghi thêm một dòng (mã nhãn + landmark) trong chế độ thu thập.
    # Việc thêm nhãn/mẫu ở đây không tự huấn luyện lại mô hình.
    if mode == 0:
        return 0
    if mode == 1:
        with open(KEYPOINT_CSV_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([number, *landmark_list])
        return times_captured + 1
    return times_captured


def draw_info_text(image, img_width, confidence, hand_sign_text):
    """Draw the current gesture result at the top-left of the BGR video frame."""
    # Chỉ hiện chữ dự đoán trực tiếp trên ảnh khi độ tin cậy đạt ngưỡng 70%.
    if hand_sign_text != "" and confidence >= 0.7:
        info_text = f"Kết quả: {hand_sign_text}"
        pil_image = Image.fromarray(cv.cvtColor(image, cv.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        draw.text(
            (20, 44),
            info_text,
            font=RESULT_FONT,
            fill=(0, 230, 118),
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
        image = cv.cvtColor(np.array(pil_image), cv.COLOR_RGB2BGR)

    return image


def draw_info(image, mode, number, times_captured):
    """Draw mode overlay text on an RGB video frame."""
    if mode == 1:
        cv.putText(
            image,
            "Reading Your Hand...",
            (16, 28),
            cv.FONT_HERSHEY_SIMPLEX,
            0.65,
            (245, 158, 11),
            2,
            cv.LINE_AA,
        )
        cv.putText(
            image,
            f"Label: {number}",
            (16, 54),
            cv.FONT_HERSHEY_SIMPLEX,
            0.65,
            (245, 158, 11),
            2,
            cv.LINE_AA,
        )
        cv.putText(
            image,
            f"Captured: {times_captured}",
            (16, 80),
            cv.FONT_HERSHEY_SIMPLEX,
            0.65,
            (245, 158, 11),
            2,
            cv.LINE_AA,
        )
    elif mode == 0:
        cv.putText(
            image,
            "Predicting...",
            (16, 28),
            cv.FONT_HERSHEY_SIMPLEX,
            0.65,
            (225, 48, 108),
            2,
            cv.LINE_AA,
        )
    return image


def resize_to_fit(pil_image, max_width, max_height, sharpen=False):
    """Resize a PIL image proportionally to fit within max dimensions."""
    src_w, src_h = pil_image.size
    if src_w <= 0 or src_h <= 0:
        return pil_image
    scale = min(max_width / src_w, max_height / src_h)
    new_size = (max(1, int(src_w * scale)), max(1, int(src_h * scale)))
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    resized = pil_image.resize(new_size, resampling)
    if sharpen:
        resized = resized.filter(ImageFilter.UnsharpMask(radius=1, percent=55, threshold=3))
    return resized


def draw_gradient_bar(canvas, width):
    """Draw a smooth horizontal Instagram-style gradient bar across a Canvas."""
    canvas.delete("all")
    segments = max(width, 1)
    n_stops = len(IG_GRADIENT_STOPS) - 1
    step = 4
    for x in range(0, segments, step):
        t = (x / segments) * n_stops
        idx = min(int(t), n_stops - 1)
        frac = t - idx
        c1, c2 = IG_GRADIENT_STOPS[idx], IG_GRADIENT_STOPS[idx + 1]
        r = int(c1[0] + (c2[0] - c1[0]) * frac)
        g = int(c1[1] + (c2[1] - c1[1]) * frac)
        b = int(c1[2] + (c2[2] - c1[2]) * frac)
        color = f"#{r:02x}{g:02x}{b:02x}"
        canvas.create_line(x, 0, x + step, 0, fill=color, width=6)


def rounded_rect_points(x1, y1, x2, y2, radius, steps=10):
    """Generate polygon points for a smooth rounded rectangle."""
    r = min(radius, max(0, (x2 - x1) / 2), max(0, (y2 - y1) / 2))
    points = []
    corners = [
        (x2 - r, y1 + r, -90, 0),
        (x2 - r, y2 - r, 0, 90),
        (x1 + r, y2 - r, 90, 180),
        (x1 + r, y1 + r, 180, 270),
    ]
    for cx, cy, start_deg, end_deg in corners:
        for i in range(steps + 1):
            angle = math.radians(start_deg + (end_deg - start_deg) * (i / steps))
            points.extend([cx + r * math.cos(angle), cy + r * math.sin(angle)])
    return points


class RoundedContainer(tk.Canvas):
    """Canvas wrapper rendering a soft-rounded card with thin 1px border."""

    def __init__(
        self,
        parent,
        bg_outer,
        bg_inner=THEME["surface"],
        border_color=THEME["border"],
        shadow_color=None,
        radius=12,
        padding=6,
        min_width=100,
        min_height=40,
    ):
        super().__init__(
            parent,
            bg=bg_outer,
            highlightthickness=0,
            bd=0,
            width=min_width,
            height=min_height,
        )
        self.bg_inner = bg_inner
        self.border_color = border_color
        self.shadow_color = None
        self.radius = 0
        self.padding = 1
        self.inner = tk.Frame(self, bg=bg_inner)
        self._window_id = self.create_window(
            self.padding, self.padding, window=self.inner, anchor="nw"
        )
        self.bind("<Configure>", self._redraw)

    def set_border_color(self, color):
        """Update the container's thin border color (e.g. on focus)."""
        self.border_color = color
        self._draw_shape(self.winfo_width(), self.winfo_height())

    def _redraw(self, event):
        w, h = event.width, event.height
        inner_w = max(1, w - 2 * self.padding)
        inner_h = max(1, h - 2 * self.padding - (1 if self.shadow_color else 0))
        self.itemconfigure(self._window_id, width=inner_w, height=inner_h)
        self._draw_shape(w, h)

    def _draw_shape(self, w, h):
        if w < 8 or h < 8:
            return
        self.delete("card_shape")
        bottom_pad = 2 if self.shadow_color else 1
        if self.shadow_color:
            shadow_pts = rounded_rect_points(1, 2, w - 1, h - 1, self.radius)
            self.create_polygon(
                shadow_pts,
                fill=self.shadow_color,
                outline=self.shadow_color,
                width=1,
                tags="card_shape",
            )
        pts = rounded_rect_points(1, 1, w - 1, h - bottom_pad, self.radius)
        self.create_polygon(
            pts,
            fill=self.bg_inner,
            outline=self.border_color,
            width=1,
            tags="card_shape",
        )
        self.tag_lower("card_shape")


class RoundedButton(tk.Canvas):
    """Flat modern button with rounded corners and hover states."""

    def __init__(
        self,
        parent,
        text,
        command,
        bg_parent=THEME["surface"],
        variant="secondary",
        padx=14,
        pady=7,
        radius=9,
        font=("Segoe UI", 9, "bold"),
    ):
        palette = {
            "primary": (THEME["accent"], THEME["accent_hover"], "#FFFFFF", THEME["accent"]),
            "secondary": (
                THEME["btn_secondary"],
                THEME["btn_secondary_hover"],
                THEME["text"],
                THEME["border"],
            ),
            "danger": (
                THEME["btn_danger"],
                THEME["btn_danger_hover"],
                THEME["btn_danger_fg"],
                "#FECACA",
            ),
        }
        self._fill, self._hover_fill, self._fg, self._outline = palette[variant]
        self._current_fill = self._fill
        self._command = command
        self._radius = 0
        self._text = text
        self._font = font

        probe = tk.Label(parent, text=text, font=font)
        text_w = probe.winfo_reqwidth()
        text_h = probe.winfo_reqheight()
        probe.destroy()

        w = text_w + padx * 2
        h = text_h + pady * 2
        super().__init__(
            parent,
            width=w,
            height=h,
            bg=bg_parent,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self._draw(w, h)
        self.bind("<Configure>", lambda e: self._draw(e.width, e.height))
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonRelease-1>", self._on_click)

    def set_text(self, text):
        self._text = text
        self.itemconfigure(self._text_id, text=text)

    def _draw(self, w, h):
        self.delete("all")
        pts = rounded_rect_points(1, 1, max(3, w - 1), max(3, h - 1), self._radius)
        self._bg_id = self.create_polygon(
            pts, fill=self._current_fill, outline=self._outline, width=1
        )
        self._text_id = self.create_text(
            w / 2, h / 2, text=self._text, fill=self._fg, font=self._font
        )

    def _on_enter(self, _event):
        self._current_fill = self._hover_fill
        self.itemconfigure(self._bg_id, fill=self._current_fill)

    def _on_leave(self, _event):
        self._current_fill = self._fill
        self.itemconfigure(self._bg_id, fill=self._current_fill)

    def _on_click(self, event):
        if 0 <= event.x <= self.winfo_width() and 0 <= event.y <= self.winfo_height():
            self._command()


class SignLanguageApp:
    """Instagram-inspired light Tkinter app for real-time hand gesture recognition."""

    def __init__(self, args):
        self.args = args
        # Trạng thái ứng dụng: chế độ, ký tự ổn định, câu đang ghép và lịch sử.
        self.running = True
        self.mode = 0
        self.number = 0
        self.times_captured = 0
        self.prev_char = ""
        self.char_count = 0
        self.space_count = 0
        self.expression = ""
        self.word_history = []
        self.translated_history = []
        self.ai_sentence = ""
        self.ai_source_sentence = ""
        self._ai_busy = False
        self._ai_queue = queue.Queue()
        self._photo_ref = None
        self._chart_photo = None
        self._logo_photo = None

        # Tạo cửa sổ Tkinter, thiết lập giao diện và xử lý sự kiện đóng cửa sổ.
        self.root = tk.Tk()
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1500x850")
        self.root.minsize(1290, 700)
        self.root.configure(bg=THEME["bg"])
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._load_window_icon()
        self._configure_ttk_styles()
        self._build_ui()
        self._bind_shortcuts()

        # Nạp tên nhãn và mô hình TFLite đã huấn luyện để dự đoán thời gian thực.
        self.labels = self._load_labels()
        self.keypoint_classifier = KeyPointClassifier(model_path=MODEL_PATH)
        # MediaPipe phát hiện landmark bàn tay; tối đa hai tay trong mỗi khung hình.
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=args.use_static_image_mode,
            max_num_hands=2,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        )

        # Mở camera và yêu cầu độ phân giải đầu vào.
        self.cap = cv.VideoCapture(args.device)
        self.cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
        self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

        if not self.cap.isOpened():
            self.video_label.configure(
                text="Không tìm thấy camera.\nVui lòng kiểm tra thiết bị kết nối.",
                fg="#D4D4D8",
                font=("Segoe UI", 12, "bold"),
            )

    def _load_window_icon(self):
        if os.path.exists(LOGO_PATH):
            try:
                icon = tk.PhotoImage(file=LOGO_PATH)
                self.root.iconphoto(False, icon)
                self._icon_ref = icon
            except tk.TclError:
                pass

    def _configure_ttk_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "IgPink.Horizontal.TProgressbar",
            troughcolor=THEME["btn_secondary"],
            background=THEME["ig_pink"],
            bordercolor=THEME["border"],
            lightcolor=THEME["ig_pink"],
            darkcolor=THEME["ig_pink"],
            thickness=8,
        )

    def _create_card(
        self,
        parent,
        title,
        right_widget_factory=None,
        min_width=240,
        min_height=120,
        center_title=False,
    ):
        card = RoundedContainer(
            parent,
            bg_outer=THEME["bg"],
            bg_inner=THEME["surface"],
            border_color=THEME["border"],
            shadow_color=THEME["shadow"],
            radius=12,
            padding=4,
            min_width=min_width,
            min_height=min_height,
        )
        header = tk.Frame(card.inner, bg=THEME["surface"])
        header.pack(fill="x")

        title_label = tk.Label(
            header,
            text=title,
            bg=THEME["surface"],
            fg=THEME["text"],
            font=("Segoe UI", 10, "bold"),
        )
        if center_title:
            title_label.pack(fill="x")
        else:
            title_label.pack(side="left")

        if right_widget_factory is not None:
            right_widget = right_widget_factory(header)
            right_widget.pack(side="right")

        tk.Frame(card.inner, bg=THEME["border"], height=1).pack(fill="x")

        body = tk.Frame(card.inner, bg=THEME["surface"])
        body.pack(fill="both", expand=True)
        return card, body

    def _create_pill_badge(self, parent, text, bg, fg):
        pill = RoundedContainer(
            parent,
            bg_outer=THEME["surface"],
            bg_inner=bg,
            border_color=bg,
            radius=12,
            padding=2,
            min_width=116,
            min_height=28,
        )
        label = tk.Label(
            pill.inner,
            text=text,
            bg=bg,
            fg=fg,
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=2,
        )
        label.pack()
        return pill, label

    def _build_ui(self):
        # Signature 3px Instagram gradient bar at top
        self.gradient_bar = tk.Canvas(
            self.root, height=3, highlightthickness=0, bd=0, bg=THEME["surface"]
        )
        self.gradient_bar.pack(fill="x", side="top")
        self.gradient_bar.bind(
            "<Configure>", lambda event: draw_gradient_bar(self.gradient_bar, event.width)
        )

        # Clean Instagram-style white top navbar
        header = tk.Frame(self.root, bg=THEME["surface"], height=52)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        header_inner = tk.Frame(header, bg=THEME["surface"])
        header_inner.pack(fill="both", expand=True)

        if os.path.exists(LOGO_PATH):
            logo_img = resize_to_fit(Image.open(LOGO_PATH).convert("RGBA"), 28, 28)
            self._logo_photo = ImageTk.PhotoImage(logo_img)
            tk.Label(
                header_inner,
                image=self._logo_photo,
                bg=THEME["surface"],
            ).pack(side="left")

        tk.Label(
            header_inner,
            text=APP_TITLE,
            bg=THEME["surface"],
            fg=THEME["text"],
            font=("Segoe UI", 12, "bold"),
        ).pack(side="left")

        self.status_pill, self.status_badge = self._create_pill_badge(
            header_inner, "● Đang nhận diện", THEME["green_soft"], THEME["green"]
        )
        self.status_pill.pack(side="right")

        tk.Frame(self.root, bg=THEME["border"], height=1).pack(fill="x")

        # 3-column balanced Instagram layout
        main_area = tk.Frame(self.root, bg=THEME["bg"])
        main_area.pack(fill="both", expand=True)
        main_area.grid_rowconfigure(0, weight=1)
        main_area.grid_columnconfigure(0, weight=3, minsize=390)
        main_area.grid_columnconfigure(1, weight=5, minsize=600)
        main_area.grid_columnconfigure(2, weight=0, minsize=300)

        # Left column: Wider completed sentences/words history card
        left_card, left_body = self._create_card(
            main_area,
            "Lịch sử câu / từ hoàn chỉnh",
            lambda parent: RoundedButton(
                parent, "Xóa", self.clear_history, variant="secondary", padx=10, pady=3, radius=7
            ),
            min_width=350,
            min_height=420,
        )
        left_card.grid(row=0, column=0, sticky="nsew")

        history_box = RoundedContainer(
            left_body,
            bg_outer=THEME["surface"],
            bg_inner=THEME["surface_alt"],
            border_color=THEME["border"],
            radius=10,
            padding=4,
            min_width=290,
            min_height=240,
        )
        history_box.pack(fill="both", expand=True)

        scrollbar = tk.Scrollbar(history_box.inner, orient="vertical")
        self.history_text = tk.Text(
            history_box.inner,
            width=24,
            height=14,
            wrap="word",
            bg=THEME["surface_alt"],
            fg=THEME["text"],
            font=("Segoe UI", 11),
            relief="flat",
            bd=0,
            padx=0,
            pady=0,
            spacing1=0,
            spacing3=0,
            state="disabled",
            yscrollcommand=scrollbar.set,
        )
        scrollbar.configure(command=self.history_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.history_text.pack(side="left", fill="both", expand=True)

        tk.Label(
            left_body,
            text="KẾT QUẢ CÂU VỪA DỊCH",
            bg=THEME["surface"],
            fg=THEME["green"],
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).pack(fill="x")

        self.ai_sentence_text = tk.Text(
            left_body,
            width=44,
            height=7,
            wrap="word",
            bg=THEME["surface"],
            fg=THEME["text"],
            font=("Segoe UI", 11),
            relief="flat",
            bd=0,
            padx=4,
            pady=4,
            highlightthickness=1,
            highlightbackground=THEME["border"],
            highlightcolor=THEME["accent"],
            state="disabled",
        )
        self.ai_sentence_text.pack(fill="x")
        self._set_ai_sentence_display("Bản dịch tiếng Việt sẽ hiển thị tại đây.")

        history_footer = tk.Frame(left_body, bg=THEME["surface"])
        history_footer.pack(fill="x")

        self.word_count_label = tk.Label(
            history_footer,
            text="Tổng số câu/từ: 0",
            bg=THEME["surface"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 9),
        )
        self.word_count_label.pack(side="left")

        self.ai_btn = RoundedButton(
            history_footer,
            "Dịch câu bằng AI",
            self.translate_sentence,
            variant="primary",
            padx=10,
            pady=4,
            radius=0,
        )
        self.ai_btn.pack(side="right")
        self.copy_btn = RoundedButton(
            history_footer,
            "Sao chép",
            self.copy_history,
            variant="secondary",
            padx=12,
            pady=4,
            radius=0,
        )
        self.copy_btn.pack(side="right")

        # Center column: Big Instagram Feed-style Camera Card + Result + Word Builder
        center_col = tk.Frame(main_area, bg=THEME["bg"])
        center_col.grid(row=0, column=1, sticky="nsew")
        center_col.grid_rowconfigure(0, weight=1)
        center_col.grid_columnconfigure(0, weight=1)

        cam_card, cam_body = self._create_card(
            center_col,
            "Nhận diện trực tiếp",
            lambda parent: tk.Label(
                parent,
                text="HD • Trực tiếp",
                bg=THEME["surface"],
                fg=THEME["green"],
                font=("Segoe UI", 9, "bold"),
            ),
            min_width=520,
            min_height=340,
        )
        cam_card.grid(row=0, column=0, sticky="nsew")

        cam_frame = RoundedContainer(
            cam_body,
            bg_outer=THEME["surface"],
            bg_inner=THEME["viewport_bg"],
            border_color=THEME["viewport_bg"],
            radius=10,
            padding=3,
            min_width=480,
            min_height=300,
        )
        cam_frame.pack(fill="both", expand=True)
        self.cam_viewport = cam_frame.inner
        self.video_label = tk.Label(self.cam_viewport, bg=THEME["viewport_bg"])
        self.video_label.pack(expand=True)

        # Live letter result + word composition rounded card
        bottom_card = RoundedContainer(
            center_col,
            bg_outer=THEME["bg"],
            bg_inner=THEME["surface"],
            border_color=THEME["border"],
            shadow_color=THEME["shadow"],
            radius=12,
            padding=4,
            min_width=520,
            min_height=185,
        )
        bottom_card.grid(row=1, column=0, sticky="ew")

        result_strip = tk.Frame(bottom_card.inner, bg=THEME["surface"])
        result_strip.pack(fill="x")

        self.result_var = tk.StringVar(value="KẾT QUẢ: __")
        tk.Label(
            result_strip,
            textvariable=self.result_var,
            bg=THEME["surface"],
            fg=THEME["green"],
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")

        conf_box = tk.Frame(result_strip, bg=THEME["surface"])
        conf_box.pack(side="right")

        self.confidence_var = tk.StringVar(value="Độ tin cậy: 0%")
        tk.Label(
            conf_box,
            textvariable=self.confidence_var,
            bg=THEME["surface"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="e")

        self.confidence_bar = ttk.Progressbar(
            conf_box,
            style="IgPink.Horizontal.TProgressbar",
            orient="horizontal",
            length=170,
            mode="determinate",
            maximum=100,
        )
        self.confidence_bar.pack(anchor="e")

        tk.Frame(bottom_card.inner, bg=THEME["border"], height=1).pack(fill="x")

        word_body = tk.Frame(bottom_card.inner, bg=THEME["surface"])
        word_body.pack(fill="x")

        word_label_row = tk.Frame(word_body, bg=THEME["surface"])
        word_label_row.pack(fill="x")
        tk.Label(
            word_label_row,
            text="Từ đang ghép (không dấu)",
            bg=THEME["surface"],
            fg=THEME["text"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")
        tk.Label(
            word_label_row,
            text="Ghép xong bấm Kết thúc từ",
            bg=THEME["surface"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 9),
        ).pack(side="right")

        entry_box = RoundedContainer(
            word_body,
            bg_outer=THEME["surface"],
            bg_inner=THEME["surface_alt"],
            border_color=THEME["border"],
            radius=9,
            padding=4,
            min_width=400,
            min_height=38,
        )
        entry_box.pack(fill="x")

        self.word_var = tk.StringVar(value="")
        self.word_entry = tk.Entry(
            entry_box.inner,
            textvariable=self.word_var,
            bg=THEME["surface_alt"],
            fg=THEME["text"],
            insertbackground=THEME["accent"],
            relief="flat",
            bd=0,
            font=("Segoe UI", 14, "bold"),
        )
        self.word_entry.pack(fill="x", ipady=2)
        self.word_entry.bind(
            "<FocusIn>", lambda _e: entry_box.set_border_color(THEME["accent"])
        )
        self.word_entry.bind(
            "<FocusOut>", lambda _e: entry_box.set_border_color(THEME["border"])
        )

        btn_row = tk.Frame(word_body, bg=THEME["surface"])
        btn_row.pack(fill="x")

        RoundedButton(
            btn_row, "Kết thúc từ", self.finish_word, variant="primary", padx=14, pady=6, radius=0
        ).pack(side="left")
        RoundedButton(
            btn_row, "Khoảng trắng", self.insert_space, variant="secondary", padx=12, pady=6, radius=0
        ).pack(side="left")
        RoundedButton(
            btn_row, "Xóa 1 ký tự", self.backspace_char, variant="secondary", padx=12, pady=6, radius=0
        ).pack(side="left")
        RoundedButton(
            btn_row, "Xóa từ", self.clear_word, variant="danger", padx=12, pady=6, radius=0
        ).pack(side="right")

        # Right column: Wider Bảng chữ cái card
        right_card, right_body = self._create_card(
            main_area,
            "Bảng chữ cái",
            min_width=290,
            min_height=420,
            center_title=True,
        )
        right_card.grid(row=0, column=2, sticky="nsew")

        chart_path = (
            SIGN_CHART_LIGHT_PATH
            if os.path.exists(SIGN_CHART_LIGHT_PATH)
            else SIGN_CHART_FALLBACK_PATH
        )
        if os.path.exists(chart_path):
            chart_img = resize_to_fit(
                Image.open(chart_path).convert("RGBA"), 270, 600
            )
            self._chart_photo = ImageTk.PhotoImage(chart_img)
            tk.Label(
                right_body,
                image=self._chart_photo,
                bg=THEME["surface"],
            ).pack(fill="both", expand=True)

        self._refresh_history_view()

    def _bind_shortcuts(self):
        self.root.bind("<Escape>", lambda _e: self.on_close())
        self.word_entry.bind("<Return>", lambda _e: self.finish_word())
        self.root.bind("<KeyPress-n>", self._on_mode_normal)
        self.root.bind("<KeyPress-k>", self._on_mode_collect)

    def _set_status_badge(self, text, bg, fg):
        self.status_badge.configure(text=text, bg=bg, fg=fg)
        self.status_pill.bg_inner = bg
        self.status_pill.set_border_color(bg)

    def _on_mode_normal(self, event):
        if event.widget is self.word_entry:
            return
        # Phím N chuyển về nhận diện; phím K mở chế độ thu mẫu.
        self.mode = 0
        self._set_status_badge("● Đang nhận diện", THEME["green_soft"], THEME["green"])

    def _on_mode_collect(self, event):
        if event.widget is self.word_entry:
            return
        sign_name = simpledialog.askstring(
            "Thu thập mẫu mới",
            "Nhập tên nhãn cử chỉ mới:",
            parent=self.root,
        )
        if not sign_name:
            return
        sign_name = sign_name.strip()
        if not sign_name:
            return
        with open(LABELS_PATH, mode="a", newline="", encoding="utf-8-sig") as f:
            # Thêm tên nhãn vào cuối file; mã của nhãn mới là vị trí dòng cuối.
            csv.writer(f).writerow([sign_name])
        self.labels = self._load_labels()
        self.number = len(self.labels) - 1
        self.mode = 1
        self.times_captured = 0
        self._set_status_badge("● Thu thập mẫu", THEME["ig_amber_soft"], THEME["ig_amber"])

    def _load_labels(self):
        # Thứ tự các dòng phải khớp thứ tự mã lớp đầu ra của mô hình.
        with open(LABELS_PATH, encoding="utf-8-sig") as f:
            return [row[0] for row in csv.reader(f) if row]

    def _sync_expression_from_entry(self):
        self.expression = self.word_var.get()

    def _assembled_sentence(self):
        self._sync_expression_from_entry()
        words = list(self.word_history)
        current_word = self.expression.strip()
        if current_word:
            words.append(current_word)
        return " ".join(words).strip()

    def _clear_ai_sentence(self):
        self.ai_sentence = ""
        self.ai_source_sentence = ""
        self._set_ai_sentence_display("")

    def _set_ai_sentence_display(self, text):
        self.ai_sentence_text.configure(state="normal")
        self.ai_sentence_text.delete("1.0", tk.END)
        if text:
            self.ai_sentence_text.insert("1.0", text)
        self.ai_sentence_text.configure(state="disabled")

    def append_sign(self, sign):
        """Append a recognized character to the active word buffer."""
        # Đưa ký tự được nhận diện vào ô từ hiện tại và xóa kết quả AI cũ nếu có.
        self._sync_expression_from_entry()
        if sign == " " and (not self.expression or self.expression.endswith(" ")):
            return
        self._clear_ai_sentence()
        self.expression += str(sign)
        self.word_var.set(self.expression)
        self.word_entry.icursor(tk.END)

    def insert_space(self):
        self.append_sign(" ")

    def backspace_char(self):
        self._sync_expression_from_entry()
        if self.expression:
            self._clear_ai_sentence()
            self.expression = self.expression[:-1]
            self.word_var.set(self.expression)

    def clear_word(self):
        self._clear_ai_sentence()
        self.expression = ""
        self.word_var.set("")

    def finish_word(self):
        """Commit the assembled word to history and clear the current word box."""
        # Chốt từ hiện tại vào lịch sử rồi xóa bộ đệm để bắt đầu từ tiếp theo.
        self._sync_expression_from_entry()
        word = self.expression.strip()
        if not word:
            return
        self.word_history.append(word)
        self._refresh_history_view()
        self.clear_word()
        self.prev_char = ""
        self.char_count = 0

    def clear_history(self):
        self.word_history.clear()
        self.translated_history.clear()
        self._clear_ai_sentence()
        self._refresh_history_view()

    def copy_history(self):
        sentences = [translation for _, translation in self.translated_history]
        current_sentence = self._assembled_sentence()
        if current_sentence:
            sentences.append(current_sentence)
        if not sentences:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(sentences))
        self.copy_btn.set_text("Đã chép!")
        self.root.after(1200, lambda: self.copy_btn.set_text("Sao chép"))

    def translate_sentence(self):
        # Chạy yêu cầu AI nền để giao diện không bị treo trong lúc chờ mạng.
        sentence = self._assembled_sentence()
        if not sentence:
            messagebox.showwarning(
                "Chưa có câu",
                "Hãy ghép ít nhất một từ trước khi dịch.",
                parent=self.root,
            )
            return
        if self._ai_busy:
            return

        self._ai_busy = True
        self._set_ai_sentence_display("Đang hoàn thiện câu...")
        self.ai_btn.set_text("Đang xử lý...")
        threading.Thread(
            target=self._translate_sentence_in_background,
            args=(sentence,),
            daemon=True,
        ).start()

    def _translate_sentence_in_background(self, sentence):
        # Luồng nền không cập nhật Tkinter trực tiếp; kết quả được gửi qua queue.
        try:
            result = translate_sentence_with_gemini(sentence)
        except (requests.RequestException, RuntimeError, ValueError) as error:
            self._ai_queue.put((sentence, "", str(error)))
        else:
            self._ai_queue.put((sentence, result, ""))

    def _poll_ai_result(self):
        # Luồng giao diện định kỳ lấy kết quả từ queue và cập nhật các widget.
        try:
            while True:
                sentence, result, error = self._ai_queue.get_nowait()
                self._ai_busy = False
                self.ai_btn.set_text("Dịch câu bằng AI")
                if self._assembled_sentence() != sentence:
                    self._set_ai_sentence_display(
                        "Câu đã thay đổi. Hãy bấm dịch lại để cập nhật kết quả."
                    )
                elif error:
                    self._set_ai_sentence_display("Không thể dịch câu.")
                    messagebox.showerror(
                        "Không thể dịch câu",
                        error,
                        parent=self.root,
                    )
                else:
                    self.ai_sentence = result
                    self.ai_source_sentence = sentence
                    self._set_ai_sentence_display(f"{sentence} - {result}")
                    self.translated_history.append((sentence, result))
                    self.word_history.clear()
                    self.expression = ""
                    self.word_var.set("")
                    self.prev_char = ""
                    self.char_count = 0
                    self._refresh_history_view()
        except queue.Empty:
            pass

        if self.running:
            self.root.after(100, self._poll_ai_result)

    def _refresh_history_view(self):
        self.history_text.configure(state="normal")
        self.history_text.delete("1.0", tk.END)
        if not self.word_history and not self.translated_history:
            self.history_text.insert(
                tk.END,
                "Chưa có nội dung.\n\nHãy thực hiện cử chỉ để ghép chữ, sau đó bấm 'Kết thúc từ'.",
            )
        else:
            for idx, (source, translation) in enumerate(
                self.translated_history, start=1
            ):
                self.history_text.insert(
                    tk.END, f"{idx}. {source} - {translation}\n"
                )
            next_index = len(self.translated_history) + 1
            for idx, word in enumerate(self.word_history, start=next_index):
                self.history_text.insert(tk.END, f"{idx}. {word}\n")
        self.history_text.configure(state="disabled")
        self.history_text.see(tk.END)
        self.word_count_label.configure(
            text=f"Tổng số câu/từ: {len(self.translated_history) + len(self.word_history)}"
        )

    def _update_letter_indicator(self, sign_text, confidence):
        if sign_text and confidence >= 0.7:
            self.result_var.set(f"KẾT QUẢ: {sign_text}")
            pct = min(100, max(0, int(round(float(confidence) * 100))))
            self.confidence_var.set(f"Độ tin cậy: {pct}%")
            self.confidence_bar["value"] = pct
        else:
            self.result_var.set("KẾT QUẢ: __")
            self.confidence_var.set("Độ tin cậy: 0%")
            self.confidence_bar["value"] = 0

    def _get_target_video_size(self):
        vw = self.cam_viewport.winfo_width()
        vh = self.cam_viewport.winfo_height()
        if vw > 200 and vh > 160:
            return max(480, vw - 6), max(320, vh - 6)
        return 740, 420

    def _process_frame(self):
        if not self.running:
            return

        # Đọc từng khung hình camera; toàn bộ nhận diện được lặp lại theo nhịp UI.
        if self.cap.isOpened():
            ret, image = self.cap.read()
            if ret:
                # Lật ngang để hình trên màn hình giống soi gương, rồi chuyển sang RGB cho MediaPipe.
                image = cv.flip(image, 1)
                debug_image = copy.deepcopy(image)
                rgb_image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
                rgb_image.flags.writeable = False
                results = self.hands.process(rgb_image)
                rgb_image.flags.writeable = True

                detected_sign = ""
                confidence = 0.0

                # Nếu phát hiện tay, chuẩn hóa landmark về cùng định dạng 84 số mà model đã học.
                if results.multi_hand_landmarks is not None:
                    no_of_hands = len(results.multi_hand_landmarks)
                    pre_processed_landmark_list = []

                    if no_of_hands == 2:
                        for hand_landmarks in results.multi_hand_landmarks:
                            landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                            pre_processed_landmark_list.extend(
                                pre_process_landmark(landmark_list)
                            )
                            mp_drawing.draw_landmarks(
                                image=debug_image,
                                landmark_list=hand_landmarks,
                                connections=self.mp_hands.HAND_CONNECTIONS,
                                landmark_drawing_spec=LANDMARK_STYLE,
                                connection_drawing_spec=CONNECTION_STYLE,
                            )
                    elif no_of_hands == 1:
                        # Với một tay, chèn 42 số 0 cho tay còn thiếu để đủ 84 đầu vào.
                        pre_processed_landmark_list = [0.0] * 42
                        for hand_landmarks in results.multi_hand_landmarks:
                            landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                            pre_processed_landmark_list.extend(
                                pre_process_landmark(landmark_list)
                            )
                            mp_drawing.draw_landmarks(
                                image=debug_image,
                                landmark_list=hand_landmarks,
                                connections=self.mp_hands.HAND_CONNECTIONS,
                                landmark_drawing_spec=LANDMARK_STYLE,
                                connection_drawing_spec=CONNECTION_STYLE,
                            )
                    else:
                        pre_processed_landmark_list = [0.0] * 84

                    # Ghi mẫu nếu đang thu thập; nếu không, hàm không ghi file.
                    self.times_captured = logging_csv(
                        self.number,
                        self.mode,
                        pre_processed_landmark_list,
                        self.times_captured,
                    )
                    # Mô hình trả về mã lớp và xác suất; tra mã lớp thành tên ký hiệu.
                    hand_sign_id, confidence = self.keypoint_classifier(
                        pre_processed_landmark_list
                    )
                    detected_sign = self.labels[hand_sign_id]

                    # Chỉ thêm ký hiệu khi xác suất >= 85% và kết quả ổn định qua nhiều khung hình.
                    if confidence >= 0.85:
                        self.space_count = 0
                        if self.prev_char == detected_sign:
                            self.char_count += 1
                        else:
                            self.prev_char = detected_sign
                            self.char_count = 0

                        self._sync_expression_from_entry()
                        last_char = self.expression[-1] if self.expression else ""
                        if self.char_count >= 10 and last_char != detected_sign:
                            self.prev_char = ""
                            self.char_count = 0
                            if detected_sign == "fullstop":
                                self.finish_word()
                            else:
                                self.append_sign(detected_sign)

                    debug_image = draw_info_text(
                        debug_image,
                        debug_image.shape[1],
                        confidence,
                        detected_sign,
                    )
                else:
                    # Không thấy tay liên tục đủ lâu thì chèn dấu cách giữa các từ.
                    self.space_count += 1
                    self._sync_expression_from_entry()
                    if (
                        self.space_count >= 10
                        and self.expression
                        and not self.expression.endswith(" ")
                    ):
                        self.append_sign(" ")
                        self.space_count = 0

                # Cập nhật nhãn/độ tin cậy trên giao diện và hiển thị khung hình đã vẽ landmark.
                self._update_letter_indicator(detected_sign, confidence)

                display_rgb = cv.cvtColor(debug_image, cv.COLOR_BGR2RGB)
                display_rgb = draw_info(
                    display_rgb, self.mode, self.number, self.times_captured
                )

                target_w, target_h = self._get_target_video_size()
                pil_frame = resize_to_fit(
                    Image.fromarray(display_rgb), target_w, target_h, sharpen=True
                )
                self._photo_ref = ImageTk.PhotoImage(pil_frame)
                self.video_label.configure(image=self._photo_ref, text="")

        # Lên lịch xử lý khung hình tiếp theo mà không khóa vòng lặp giao diện.
        if self.running:
            self.root.after(10, self._process_frame)

    def on_close(self):
        if not self.running:
            return
        # Dừng vòng lặp, giải phóng camera và đóng cửa sổ an toàn.
        self.running = False
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        cv.destroyAllWindows()
        self.root.destroy()

    def run(self):
        self.root.after(10, self._process_frame)
        self.root.after(100, self._poll_ai_result)
        self.root.mainloop()


def main():
    # Điểm bắt đầu chương trình: đọc tham số, tạo ứng dụng và chạy giao diện.
    args = get_args()
    app = SignLanguageApp(args)
    app.run()


if __name__ == "__main__":
    main()
