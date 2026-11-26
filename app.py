"""Giao diện Tkinter: chữ viết tay và phát hiện hình học."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import torch
from PIL import Image, ImageDraw, ImageTk, ImageOps
from networks import CNN, SHAPE_LABELS
from imaging import foreground, shape_foreground, digit_tensor, tensor_from_mask, components

ROOT = Path(__file__).resolve().parent


class App:
    def __init__(self, window):
        self.window = window
        window.title('Chương 7 – CNN nhận dạng chữ số và hình học')
        self.models = {}
        self.image = Image.new('RGB', (560, 400), 'white')
        self.previous = None
        self.original = self.image.copy()
        self.drawing = tk.BooleanVar(value=True)
        toolbar = tk.Frame(window)
        toolbar.pack(fill='x', padx=8, pady=8)
        for label, command in [('Mở ảnh', self.open_image), ('Xóa / vẽ mới', self.clear),
                               ('Nhận dạng chữ số', self.predict_digit), ('Phát hiện hình', self.detect_shapes),
                               ('Khôi phục ảnh', self.restore)]:
            tk.Button(toolbar, text=label, command=lambda fn=command: self.run(fn)).pack(side='left', padx=4)
        tk.Checkbutton(window, text='Cho phép vẽ lên ảnh', variable=self.drawing).pack(anchor='w', padx=12)
        self.canvas = tk.Canvas(window, width=560, height=400, bg='white')
        self.canvas.pack(padx=12, pady=8)
        self.canvas.bind('<Button-1>', self.start)
        self.canvas.bind('<B1-Motion>', self.paint)
        self.canvas.bind('<ButtonRelease-1>', lambda e: setattr(self, 'previous', None))
        self.status = tk.StringVar(value='Vẽ một chữ số lớn ở giữa, hoặc mở ảnh có các hình tách rời trên nền đồng nhất.')
        tk.Label(window, textvariable=self.status, wraplength=560).pack(padx=12, pady=10)
        self.refresh()

    def run(self, fn):
        try:
            fn()
        except Exception as error:
            messagebox.showerror('Không thể xử lý', str(error))

    def refresh(self):
        self.canvas.configure(width=self.image.width, height=self.image.height)
        self.photo = ImageTk.PhotoImage(self.image)
        self.canvas.delete('all')
        self.canvas.create_image(0, 0, anchor='nw', image=self.photo)

    def start(self, event):
        if not self.drawing.get():
            return
        self.previous = (event.x, event.y)
        self.paint(event)

    def paint(self, event):
        if not self.drawing.get():
            return
        x, y = event.x, event.y
        draw = ImageDraw.Draw(self.image)
        if self.previous:
            draw.line([self.previous, (x,y)], fill='black', width=18)
        draw.ellipse((x-9,y-9,x+9,y+9), fill='black')
        self.previous = (x,y)
        self.refresh()

    def clear(self):
        self.image = Image.new('RGB', (560,400), 'white')
        self.original = self.image.copy()
        self.drawing.set(True)
        self.previous = None
        self.refresh()
        self.status.set('Vẽ một chữ số để nhận dạng.')

    def restore(self):
        self.image = self.original.copy()
        self.previous = None
        self.refresh()
        self.status.set('Đã khôi phục ảnh gốc, bỏ các nét vẽ thêm trong ứng dụng.')

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[('Ảnh', '*.png *.jpg *.jpeg *.bmp *.webp')])
        if path:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert('RGB')
            image.thumbnail((560,400), Image.Resampling.LANCZOS)
            self.image = image
            self.original = image.copy()
            self.drawing.set(False)
            self.previous = None
            self.refresh()
            self.status.set('Đã mở ảnh. Chọn chức năng nhận dạng.')

    def model(self, task, classes):
        if task not in self.models:
            path = ROOT/'models'/f'{task}.pt'
            if not path.exists():
                raise ValueError(f'Chưa có mô hình. Chạy: python train.py --task {task} --epochs 5')
            model = CNN(classes)
            weights = torch.load(path, map_location='cpu', weights_only=True)
            if task == 'shapes' and weights['classifier.4.weight'].shape[0] != len(SHAPE_LABELS):
                raise ValueError('Mô hình hình học cũ chưa phân biệt đủ bốn loại. '
                                 'Hãy chạy lại: python train.py --task shapes --epochs 10')
            model.load_state_dict(weights)
            self.models[task] = model.eval()
        return self.models[task]

    def predict_digit(self):
        if not foreground(self.image).any():
            raise ValueError('Hãy vẽ hoặc mở ảnh một chữ số trước.')
        with torch.inference_mode():
            probabilities = self.model('mnist', 10)(digit_tensor(self.image).unsqueeze(0)).softmax(1)[0]
        top = probabilities.topk(3)
        self.status.set('Dự đoán: ' + ' | '.join(f'{i.item()}: {p.item():.1%}' for p,i in zip(top.values, top.indices)))

    def detect_shapes(self):
        model = self.model('shapes', len(SHAPE_LABELS))
        self.refresh()
        labels = SHAPE_LABELS
        counts = [0] * 4
        with torch.inference_mode():
            for box, mask in components(shape_foreground(self.image), min_area=45):
                probabilities = model(tensor_from_mask(mask,64).unsqueeze(0)).softmax(1)[0]
                confidence, label = probabilities.max(0)
                index = label.item()
                known = index < 4 and confidence.item() >= .7
                if known:
                    counts[index] += 1
                color = '#008542' if known else '#986000'
                text = f'{labels[index]} {confidence.item():.0%}' if known else 'Khác / chưa xác định'
                self.canvas.create_rectangle(*box, outline=color, width=2)
                self.canvas.create_text(box[0], max(10,box[1]-10), anchor='w',
                                        text=text, fill=color)
        self.status.set(' | '.join(f'{labels[i]}: {counts[i]}' for i in range(4))
                        + '. Ngưỡng phân loại: 70%.')


if __name__ == '__main__':
    root = tk.Tk()
    App(root)
    root.mainloop()
