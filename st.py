import streamlit as st
import cv2
import cv2.aruco as aruco
import numpy as np
from PIL import Image
import io

# --- عنوان و توضیحات ---
st.title("🎯 تصحیح و کراپ برگه A4 با ArUco")
st.write("تصویر خود را آپلود کنید. سیستم مارکرهای گوشه را تشخیص داده و برگه را تصحیح می‌کند.")

# --- آپلود تصویر ---
uploaded_file = st.file_uploader("📷 تصویر را آپلود کنید", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # --- خواندن تصویر ---
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        st.error("❌ خطا در بارگذاری تصویر.")
        st.stop()

    # --- پیش‌پردازش ---
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # --- تنظیمات ArUco ---
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parameters = aruco.DetectorParameters()
    parameters.adaptiveThreshConstant = 3
    parameters.minMarkerPerimeterRate = 0.002
    parameters.maxMarkerPerimeterRate = 6.0
    parameters.polygonalApproxAccuracyRate = 0.013
    parameters.minCornerDistanceRate = 0.02
    parameters.minDistanceToBorder = 4

    # --- تشخیص مارکرها ---
    corners, ids, _ = aruco.detectMarkers(thresh, aruco_dict, parameters=parameters)

    if ids is None:
        st.warning("⚠️ هیچ مارکری پیدا نشد. لطفاً تصویر را با نور بهتر یا زاویهٔ مناسب‌تر آپلود کنید.")
        st.stop()

    # --- ساخت دیکشنری ID به گوشه ---
    id_to_corner = {3: 'top-left', 4: 'top-right', 1: 'bottom-left', 2: 'bottom-right'}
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
        missing = [k for k in required if k not in corner_points]
        st.warning(f"⚠️ گوشه(های) مفقود: {missing}")
        st.stop()

    # --- محاسبه تبدیل همگرایی ---
    src_pts = np.array([
        corner_points['top-left'],
        corner_points['top-right'],
        corner_points['bottom-right'],
        corner_points['bottom-left']
    ], dtype=np.float32)

    # --- مقصد: تصویر A4 با اندازه 620x877 (مقیاس کوچک‌تر برای نمایش)
    dst_pts = np.array([
        [0, 0],
        [620, 0],
        [620, 877],
        [0, 877]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, M, (620, 877))

    # --- نمایش تصویر تصحیح شده ---
    st.subheader("📄 تصویر تصحیح شده (A4)")
    st.image(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB), caption="تصویر تصحیح شده", use_column_width=True)

    # --- ورود تعداد مناطق کراپ ---
    n_cell = st.number_input("🔢 تعداد مناطق کراپ", min_value=1, max_value=150, value=1, step=1)

    # --- ذخیره مناطق کراپ شده در session_state ---
    if 'cropped_regions' not in st.session_state:
        st.session_state.cropped_regions = []

    # --- فرم برای هر منطقه ---
    st.subheader("✂️ ورود مختصات مناطق کراپ")

    for i in range(n_cell):
        with st.expander(f"📌 منطقه {i+1}", expanded=False):
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                x1 = st.number_input(f"x1 منطقه {i+1}", min_value=0, max_value=620, value=235, key=f"x1_{i}")
            with col2:
                y1 = st.number_input(f"y1 منطقه {i+1}", min_value=0, max_value=877, value=760, key=f"y1_{i}")
            with col3:
                x2 = st.number_input(f"x2 منطقه {i+1}", min_value=0, max_value=620, value=268, key=f"x2_{i}")
            with col4:
                y2 = st.number_input(f"y2 منطقه {i+1}", min_value=0, max_value=877, value=795, key=f"y2_{i}")

            if st.button(f"✅ کراپ منطقه {i+1}", key=f"btn_{i}"):
                if x1 >= x2 or y1 >= y2:
                    st.error(f"❌ x1 باید کوچک‌تر از x2 و y1 کوچک‌تر از y2 باشد. (منطقه {i+1})")
                else:
                    cropped = warped[y1:y2, x1:x2].copy()
                    st.session_state.cropped_regions.append({
                        'index': i+1,
                        'coords': (x1, y1, x2, y2),
                        'image': cropped
                    })
                    st.success(f"✅ منطقه {i+1} کراپ شد!")

    # --- نمایش تمام مناطق کراپ شده ---
    if st.session_state.cropped_regions:
        st.subheader("🖼️ مناطق کراپ شده")
        cols = st.columns(3)  # 3 ستون برای نمایش همزمان
        for idx, region in enumerate(st.session_state.cropped_regions):
            with cols[idx % 3]:
                st.image(
                    cv2.cvtColor(region['image'], cv2.COLOR_BGR2RGB),
                    caption=f"منطقه {region['index']}: ({region['coords'][0]}, {region['coords'][1]}) → ({region['coords'][2]}, {region['coords'][3]})",
                    use_column_width=True
                )
                # دانلود
                buf = io.BytesIO()
                pil_img = Image.fromarray(cv2.cvtColor(region['image'], cv2.COLOR_BGR2RGB))
                pil_img.save(buf, format="PNG")
                byte_im = buf.getvalue()
                st.download_button(
                    label=f"📥 دانلود منطقه {region['index']}",
                    data=byte_im,
                    file_name=f"region_{region['index']}.png",
                    mime="image/png",
                    key=f"dl_{idx}"
                )

else:
    st.info("📁 لطفاً یک تصویر آپلود کنید.")