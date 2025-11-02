import os
import glob
import numpy as np
import cv2
import cv2.aruco as aruco
import pandas as pd
import streamlit as st
from pathlib import Path

st.title("📤 پردازش دسته‌ای تصاویر بر اساس الگوی CSV")

# --- مرحله ۱: انتخاب فایل CSV ---
csv_files = glob.glob("*.csv")
if not csv_files:
    st.warning("هیچ فایل CSV‌ای در دایرکتوری برنامه یافت نشد.")
    st.stop()

selected_csv = st.selectbox("لطفاً یک فایل CSV (الگوی امتحان) انتخاب کنید:", sorted(csv_files))
exam_name = Path(selected_csv).stem  # بدون پسوند

# خواندن CSV
try:
    df_template = pd.read_csv(selected_csv)
    required_cols = {'left', 'top', 'width', 'height', 'label'}
    if not required_cols.issubset(df_template.columns):
        st.error(f"فایل CSV باید ستون‌های {required_cols} را داشته باشد.")
        st.stop()
except Exception as e:
    st.error(f"خطا در خواندن فایل CSV: {e}")
    st.stop()

st.success(f"الگوی انتخاب‌شده: {exam_name} با {len(df_template)} مستطیل.")

# --- مرحله ۲: آپلود چند تصویر ---
uploaded_images = st.file_uploader(
    "📷 تصاویر را آپلود کنید (قابل چندگانه)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if not uploaded_images:
    st.info("لطفاً حداقل یک تصویر آپلود کنید.")
    st.stop()

# --- ایجاد پوشه مقصد ---
output_dir = Path("output") / exam_name
output_dir.mkdir(parents=True, exist_ok=True)

# --- پارامترهای ArUco (همان تنظیمات قبلی) ---
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
parameters = aruco.DetectorParameters()
parameters.adaptiveThreshConstant = 7
parameters.minMarkerPerimeterRate = 0.001
parameters.maxMarkerPerimeterRate = 8.0
parameters.polygonalApproxAccuracyRate = 0.03
parameters.minCornerDistanceRate = 0.01
parameters.minDistanceToBorder = 2

id_to_corner = {3: 'top-left', 4: 'top-right', 1: 'bottom-left', 2: 'bottom-right'}
dst_pts = np.array([[0, 0], [620, 0], [620, 877], [0, 877]], dtype=np.float32)

# --- پردازش هر تصویر ---
for img_file in uploaded_images:
    img_name = Path(img_file.name).stem  # بدون پسوند
    st.subheader(f"در حال پردازش: {img_file.name}")

    # بارگذاری تصویر
    file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        st.warning(f"⚠️ خطا در بارگذاری {img_file.name}. نادیده گرفته شد.")
        continue

    # تشخیص ArUco
    # gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    corners, ids, _ = aruco.detectMarkers(image, aruco_dict, parameters=parameters)

    if ids is None:
        st.warning(f"⚠️ مارکر در {img_file.name} یافت نشد. نادیده گرفته شد.")
        continue

    # استخراج گوشه‌ها
    corner_points = {}
    for i, marker_id in enumerate(ids.flatten()):
        if marker_id not in id_to_corner:
            continue
        pts = corners[i][0]
        if marker_id == 3:
            corner_points['top-left'] = pts[0]
        elif marker_id == 4:
            corner_points['top-right'] = pts[1]
        elif marker_id == 1:
            corner_points['bottom-left'] = pts[3]
        elif marker_id == 2:
            corner_points['bottom-right'] = pts[2]

    required = ['top-left', 'top-right', 'bottom-left', 'bottom-right']
    if not all(k in corner_points for k in required):
        st.image(image)
        st.write(corner_points)
        st.warning(f"⚠️ گوشه‌های ناقص در {img_file.name}. نادیده گرفته شد.")
        continue

    # تصحیح منظر
    src_pts = np.array([
        corner_points['top-left'],
        corner_points['top-right'],
        corner_points['bottom-right'],
        corner_points['bottom-left']
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, M, (620, 877))

    # برش و ذخیره‌سازی هر ROI
    saved_count = 0
    for idx, row in df_template.iterrows():
        x = int(row['left'])
        y = int(row['top'])
        w = int(row['width'])
        h = int(row['height'])
        label = str(row['label'])

        # مطمئن شویم مختصات در محدوده هستند
        if x < 0 or y < 0 or x + w > 620 or y + h > 877:
            st.warning(f"⚠️ ROI خارج از محدوده در {img_file.name} - ردیف {idx}")
            continue

        roi = warped[y:y+h, x:x+w]
        if roi.size == 0:
            continue

        # نام فایل: examName_originalName_labelIndex.jpg
        output_filename = f"{exam_name}_{img_name}_{idx}.jpg"
        output_path = output_dir / output_filename
        cv2.imwrite(str(output_path), roi)
        saved_count += 1

    st.success(f"✅ {saved_count} برش از {img_file.name} ذخیره شد.")

st.subheader("📁 فایل‌های خروجی")
st.write(f"تمام تصاویر در پوشه‌ی `{output_dir}` ذخیره شدند.")

# --- دکمه دانلود (اختیاری) ---
# Streamlit مستقیماً پوشه را دانلود نمی‌کند، اما می‌توانید ZIP بسازید (در صورت نیاز می‌توانم اضافه کنم)