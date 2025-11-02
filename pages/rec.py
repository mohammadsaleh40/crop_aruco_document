import pandas as pd
from PIL import Image
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import cv2
import cv2.aruco as aruco
import numpy as np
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

    # --- قسمت Canvas برای کشیدن مستطیل روی تصویر تصحیح شده ---
    st.subheader(".drawRect on Warped Image")
    
    # تنظیمات Canvas فقط برای مستطیل
    stroke_width = st.slider("Stroke width: ", 1, 25, 3)
    stroke_color = st.color_picker("Stroke color hex: ", "#FF0000")  # قرمز پیش‌فرض
    bg_color = st.color_picker("Background color hex: ", "#eee")
    
    # تبدیل تصویر تصحیح شده به فرمت PIL
    img_pil = Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
    
    # ایجاد Canvas با تصویر تصحیح شده به عنوان پس‌زمینه و فقط امکان کشیدن مستطیل
    canvas_result = st_canvas(
        fill_color="rgba(255, 0, 0, 0.1)",  # رنگ پر کردن شفاف
        stroke_width=stroke_width,
        stroke_color=stroke_color,
        background_color=bg_color,
        background_image=img_pil,  # استفاده مستقیم از شی PIL
        update_streamlit=True,
        width=620,
        height=877,  # ارتفاع متناسب با تصویر A4
        drawing_mode="rect",  # فقط مستطیل
        key="canvas_rect",
    )

    # --- ذخیره مستطیل‌های کشیده شده ---
    if "rectangles" not in st.session_state:
        st.session_state.rectangles = []
    
    if canvas_result.json_data is not None:
        objects = pd.json_normalize(canvas_result.json_data["objects"])
        for col in objects.select_dtypes(include=['object']).columns:
            objects[col] = objects[col].astype("str")
        
        # فیلتر کردن فقط مستطیل‌ها
        if not objects.empty:
            rectangles = objects[objects['type'] == 'rect']
            if not rectangles.empty:
                # تبدیل مختصات به اعداد صحیح
                rectangles['left'] = pd.to_numeric(rectangles['left'], errors='coerce').fillna(0).astype(int)
                rectangles['top'] = pd.to_numeric(rectangles['top'], errors='coerce').fillna(0).astype(int)
                rectangles['width'] = pd.to_numeric(rectangles['width'], errors='coerce').fillna(0).astype(int)
                rectangles['height'] = pd.to_numeric(rectangles['height'], errors='coerce').fillna(0).astype(int)
                
                # ذخیره اطلاعات مستطیل‌ها
                st.session_state.rectangles = rectangles[['left', 'top', 'width', 'height']].to_dict('records')

    # --- دکمه ذخیره مستطیل‌ها ---
    if st.button("💾 ذخیره مستطیل‌ها"):
        if st.session_state.rectangles:
            st.success(f"✅ {len(st.session_state.rectangles)} مستطیل ذخیره شد.")
        else:
            st.warning("⚠️ هیچ مستطیلی برای ذخیره وجود ندارد.")

    # --- نمایش و ویرایش مستطیل‌ها ---
    if st.session_state.rectangles:
        st.subheader("📋 لیست مستطیل‌ها")
        
        for i, rect in enumerate(st.session_state.rectangles):
            with st.expander(f"مستطیل {i+1} - مختصات: ({rect['left']}, {rect['top']}, {rect['width']}, {rect['height']})"):
                st.image(warped.copy()[rect['top']:rect['top']+rect['height'], rect['left']:rect['left']+rect['width']])
                # انتخاب لیبل
                label = st.text_input("برچسب",
                                    key=f"label_pos_{i}")
                
                # امتیاز مثبت
                score_positive = st.number_input(
                    f"امتیاز این بخش (مثبت) - مستطیل {i+1}",
                    min_value=0.0,
                    value=1.0,
                    step=0.25,
                    key=f"score_pos_{i}"
                )
                
                # امتیاز منفی
                score_negative = st.number_input(
                    f"امتیاز منفی این بخش - مستطیل {i+1}",
                    min_value=0.0,
                    value=0.0,
                    step=0.25,
                    key=f"score_neg_{i}"
                )
                
                # ذخیره اطلاعات در مستطیل
                rect['label'] = label
                rect['score_positive'] = score_positive
                rect['score_negative'] = score_negative
        
        # نمایش جدول نهایی
        if all('label' in rect for rect in st.session_state.rectangles):
            st.subheader("📊 جدول نهایی مستطیل‌ها")
            df_final = pd.DataFrame(st.session_state.rectangles)
            st.dataframe(df_final)

        if st.button("ذخیره دیتا فریم"):
            df_final.to_csv(path_or_buf=uploaded_file.name.split(".")[0]+".csv")
            