import os
import random
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Fashion Recommender", page_icon=":shirt:", layout="wide")

working_dir = os.path.dirname(os.path.abspath(__file__))
model_path = f"{working_dir}/trained_model/trained_fashion_mnist_model.h5"
model = tf.keras.models.load_model(model_path)

class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

fashion_recommendations = {
    "T-shirt/top": {
        "category": "Topwear",
        "age_group": "Teenagers, young adults, adults",
        "style": "Casual, streetwear, sporty",
        "occasions": "Daily wear, college, casual meetups, travel",
        "styling_tips": "Pair with jeans or shorts; add sneakers and a watch for a clean casual look.",
    },
    "Trouser": {
        "category": "Jeans / Trousers (Bottomwear)",
        "age_group": "Young adults and adults",
        "style": "Casual, business casual, formal",
        "occasions": "Office, meetings, semi-formal outings, daily wear",
        "styling_tips": "Match with a tucked shirt or polo; add a belt and loafers for a polished outfit.",
    },
    "Pullover": {
        "category": "Topwear / Layering",
        "age_group": "Teenagers, young adults, adults",
        "style": "Casual, cozy, smart casual",
        "occasions": "Winter outings, campus, travel, evening walks",
        "styling_tips": "Layer over a basic tee or shirt and combine with denim and boots.",
    },
    "Dress": {
        "category": "One-piece outfit",
        "age_group": "Kids, teenagers, young adults, adults",
        "style": "Casual, party wear, formal",
        "occasions": "Brunch, parties, dates, festive events",
        "styling_tips": "Use minimal jewelry for daytime; add heels and statement accessories for events.",
    },
    "Coat": {
        "category": "Jacket / Coat (Outerwear)",
        "age_group": "Young adults and adults",
        "style": "Formal, smart casual, winter wear",
        "occasions": "Office, winter events, business trips, evening outings",
        "styling_tips": "Layer over knitwear or a shirt; pair with boots or formal shoes.",
    },
    "Sandal": {
        "category": "Footwear",
        "age_group": "Kids, teenagers, young adults, adults",
        "style": "Casual, summer wear, vacation wear",
        "occasions": "Beaches, vacations, daily summer wear, casual outings",
        "styling_tips": "Combine with breathable outfits; add sunglasses and a tote for a relaxed vibe.",
    },
    "Shirt": {
        "category": "Topwear",
        "age_group": "Young adults and adults",
        "style": "Formal, smart casual, business casual",
        "occasions": "Office, interviews, dinners, meetings",
        "styling_tips": "Pair with trousers for formal looks or jeans for smart-casual styling.",
    },
    "Sneaker": {
        "category": "Footwear",
        "age_group": "Teenagers, young adults, adults",
        "style": "Sporty, casual, streetwear",
        "occasions": "Travel, college, gym commute, casual hangouts",
        "styling_tips": "Wear with joggers, denim, or athleisure; keep colors coordinated with the outfit.",
    },
    "Bag": {
        "category": "Accessory",
        "age_group": "Teenagers, young adults, adults",
        "style": "Casual, formal, utility",
        "occasions": "Work, college, travel, shopping",
        "styling_tips": "Choose neutral shades for daily use; match metal details with jewelry or watch color.",
    },
    "Ankle boot": {
        "category": "Footwear",
        "age_group": "Young adults and adults",
        "style": "Streetwear, winter casual, smart casual",
        "occasions": "Winter outings, evening events, casual office days",
        "styling_tips": "Style with skinny jeans, coats, or midi dresses for a balanced silhouette.",
    },
}


def inject_styles():
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at 15% 0%, #24364e 0%, #131c2a 45%, #0c1320 100%);
            color: #f2f5fb;
            font-size: 16px;
        }
        .block-container {
            max-width: 1250px;
            padding-top: 2.4rem;
            padding-bottom: 0.8rem;
        }
        .title-text {
            font-size: 1.9rem;
            font-weight: 700;
            color: #f7f9ff;
            margin-bottom: 0.2rem;
        }
        .sub-text {
            font-size: 0.95rem;
            color: rgba(228, 236, 255, 0.78);
            margin-bottom: 0.7rem;
        }
        .upload-shell {
            border: 1px solid rgba(166, 190, 219, 0.42);
            border-radius: 18px;
            padding: 0.75rem 0.8rem 0.7rem 0.8rem;
            background: rgba(33, 49, 70, 0.72);
            margin-bottom: 0.8rem;
        }
        [data-testid="stFileUploaderDropzone"] {
            min-height: 165px;
            border: 1px dashed rgba(176, 201, 232, 0.68);
            border-radius: 16px;
            background: rgba(22, 33, 49, 0.56);
        }
        [data-testid="stFileUploaderDropzone"] > div {
            padding-top: 1.3rem;
            padding-bottom: 1.3rem;
        }
        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #f4f7ff;
            margin-bottom: 0.25rem;
        }
        .section-note {
            color: rgba(223, 233, 255, 0.72);
            font-size: 0.86rem;
            margin-bottom: 0.45rem;
        }
        .example-caption {
            text-align: center;
            font-size: 0.74rem;
            color: rgba(221, 230, 249, 0.72);
            margin-top: 0.25rem;
            margin-bottom: 0.25rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .example-card {
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 12px;
            background: rgba(255, 255, 255, 0.03);
            padding: 0.35rem;
            margin-bottom: 0.35rem;
        }
        .result-card {
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 12px;
            background: rgba(255, 255, 255, 0.03);
            padding: 0.6rem;
            min-height: 86px;
            margin-bottom: 0.45rem;
        }
        .result-label {
            color: rgba(219, 231, 255, 0.72);
            font-size: 0.84rem;
            margin-bottom: 0.2rem;
        }
        .result-value {
            color: #ffffff;
            font-size: 1rem;
            font-weight: 600;
            line-height: 1.35;
        }
        div.stButton > button {
            border-radius: 10px;
            border: 1px solid rgba(186, 208, 235, 0.34);
            background: rgba(35, 52, 74, 0.75);
            color: #e8f1ff;
            font-size: 0.9rem;
            min-height: 2rem;
        }
        div.stButton > button:hover {
            border-color: rgba(201, 220, 245, 0.74);
            background: rgba(45, 65, 90, 0.88);
            color: #ffffff;
        }
        @media (max-width: 900px) {
            .title-text {
                font-size: 1.7rem;
            }
            .block-container {
                padding-top: 1rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def create_contained_thumbnail(image, thumb_size=132):
    image = image.convert("RGB")
    width, height = image.size
    if width == 0 or height == 0:
        return Image.new("RGB", (thumb_size, thumb_size), (23, 33, 49))

    scale = min(thumb_size / width, thumb_size / height)
    resized_w = max(1, int(width * scale))
    resized_h = max(1, int(height * scale))
    resized = image.resize((resized_w, resized_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (thumb_size, thumb_size), (24, 36, 53))
    x = (thumb_size - resized_w) // 2
    y = (thumb_size - resized_h) // 2
    canvas.paste(resized, (x, y))
    return canvas


def preprocess_image(image, force_invert=False, auto_invert=True):
    gray = image.convert("L")
    img_array = np.array(gray, dtype=np.float32)

    border_pixels = np.concatenate(
        [img_array[0, :], img_array[-1, :], img_array[:, 0], img_array[:, -1]]
    )
    border_mean = float(np.mean(border_pixels))
    h, w = img_array.shape
    center = img_array[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    center_mean = float(np.mean(center))

    should_invert = force_invert or (auto_invert and border_mean > center_mean)
    if should_invert:
        img_array = 255.0 - img_array
        border_mean = 255.0 - border_mean

    img_array = np.clip(img_array - border_mean, 0.0, 255.0)
    if img_array.max() > 0:
        img_array = (img_array / img_array.max()) * 255.0

    mask = img_array > 30.0
    if np.any(mask):
        ys, xs = np.where(mask)
        y_min, y_max = ys.min(), ys.max()
        x_min, x_max = xs.min(), xs.max()
        img_array = img_array[y_min : y_max + 1, x_min : x_max + 1]

    target_size = 20
    crop_h, crop_w = img_array.shape
    scale = target_size / max(crop_h, crop_w)
    new_h = max(1, int(round(crop_h * scale)))
    new_w = max(1, int(round(crop_w * scale)))
    resampling = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
    resized = Image.fromarray(img_array.astype(np.uint8)).resize((new_w, new_h), resampling)
    resized_array = np.array(resized, dtype=np.float32)

    canvas = np.zeros((28, 28), dtype=np.float32)
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized_array

    model_input = (canvas / 255.0).reshape((1, 28, 28, 1))
    preview = canvas.astype(np.uint8)
    return model_input, preview, should_invert


def get_example_images(folder_name="testing"):
    folder = Path(working_dir) / folder_name
    valid_ext = {".jpg", ".jpeg", ".png", ".webp"}
    if not folder.exists():
        return []
    ordered = sorted(
        [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in valid_ext],
        key=lambda f: f.name.lower(),
    )
    rng = random.Random(42)
    rng.shuffle(ordered)
    return ordered


def run_prediction(image, auto_invert, force_invert):
    img_array, processed_preview, used_invert = preprocess_image(
        image, force_invert=force_invert, auto_invert=auto_invert
    )
    result = model.predict(img_array, verbose=0)
    predicted_idx = int(np.argmax(result))
    prediction = class_names[predicted_idx]
    probabilities = tf.nn.softmax(result[0]).numpy()
    #confidence = float(np.max(probabilities))
    recommendation = fashion_recommendations.get(prediction)
    return prediction, recommendation, processed_preview, used_invert


def render_result_card(label, value):
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">{label}</div>
            <div class="result-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_results(prediction, recommendation):
    st.markdown("### Prediction Output")
    st.success(f"Detected Item: {prediction}")
    #st.caption(f"Confidence: {confidence:.2%}")

    if not recommendation:
        st.warning("No recommendation details found for this class.")
        return

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        render_result_card("Category", recommendation["category"])
        render_result_card("Fashion Style", recommendation["style"])
    with col2:
        render_result_card("Suitable Age Group", recommendation["age_group"])
        render_result_card("Best Occasions", recommendation["occasions"])

    st.markdown("#### Styling Suggestion")
    st.info(recommendation["styling_tips"])


inject_styles()

if "selected_source" not in st.session_state:
    st.session_state.selected_source = None
if "selected_example" not in st.session_state:
    st.session_state.selected_example = None
if "last_uploaded_signature" not in st.session_state:
    st.session_state.last_uploaded_signature = None
if "example_offset" not in st.session_state:
    st.session_state.example_offset = 0

st.markdown('<div class="title-text">Fashion Image Classifier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-text">Upload an image or choose an example to get instant fashion recommendations.</div>',
    unsafe_allow_html=True,
)

top_left, top_right = st.columns([1.05, 1], gap="medium")
with top_left:
    st.markdown('<div class="upload-shell">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Upload Image</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-note">Drag and drop or browse a fashion photo.</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload fashion image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )
    c1, c2 = st.columns(2)
    with c1:
        auto_invert = st.checkbox("Auto invert colors", value=True)
    with c2:
        force_invert = st.checkbox("Force invert colors", value=False)
    st.markdown("</div>", unsafe_allow_html=True)

with top_right:
    st.markdown('<div class="section-title">Selected Image and Result</div>', unsafe_allow_html=True)

st.markdown("### Examples")
example_images = get_example_images("testing")
if example_images:
    cards_per_view = min(8, len(example_images))
    max_offset = max(0, len(example_images) - cards_per_view)
    st.session_state.example_offset = min(st.session_state.example_offset, max_offset)

    nav_left, nav_center, nav_right = st.columns([1, 4, 1])
    with nav_left:
        prev_disabled = st.session_state.example_offset <= 0
        if st.button("Previous", disabled=prev_disabled, use_container_width=True):
            st.session_state.example_offset = max(0, st.session_state.example_offset - cards_per_view)
    with nav_center:
        st.caption(
            f"Showing {st.session_state.example_offset + 1} - "
            f"{min(st.session_state.example_offset + cards_per_view, len(example_images))} "
            f"of {len(example_images)} examples"
        )
    with nav_right:
        next_disabled = st.session_state.example_offset >= max_offset
        if st.button("Next", disabled=next_disabled, use_container_width=True):
            st.session_state.example_offset = min(max_offset, st.session_state.example_offset + cards_per_view)

    visible_examples = example_images[
        st.session_state.example_offset : st.session_state.example_offset + cards_per_view
    ]
    cols = st.columns(cards_per_view, gap="small")
    for idx, example_path in enumerate(visible_examples):
        with cols[idx]:
            st.markdown('<div class="example-card">', unsafe_allow_html=True)
            with Image.open(example_path) as thumb:
                thumbnail = create_contained_thumbnail(thumb)
                st.image(thumbnail, use_container_width=True)
            st.markdown(
                f'<div class="example-caption">{example_path.stem}</div>',
                unsafe_allow_html=True,
            )
            if st.button("Select", key=f"example_{st.session_state.example_offset + idx}", use_container_width=True):
                st.session_state.selected_source = "example"
                st.session_state.selected_example = str(example_path)
            st.markdown("</div>", unsafe_allow_html=True)
else:
    st.info("No images found in the testing folder.")

if uploaded_file is not None:
    current_signature = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.last_uploaded_signature != current_signature:
        st.session_state.selected_source = "upload"
        st.session_state.selected_example = None
        st.session_state.last_uploaded_signature = current_signature
else:
    st.session_state.last_uploaded_signature = None
    if st.session_state.selected_source == "upload":
        st.session_state.selected_source = None

st.markdown("---")
selected_image = None
selected_name = ""
if st.session_state.selected_source == "upload" and uploaded_file is not None:
    selected_image = Image.open(uploaded_file)
    selected_name = uploaded_file.name
elif st.session_state.selected_source == "example" and st.session_state.selected_example:
    selected_image = Image.open(st.session_state.selected_example)
    selected_name = Path(st.session_state.selected_example).name

with top_right:
    if selected_image is None:
        st.info("Upload a file or click one example to run classification.")
    else:
        st.image(selected_image, caption=f"Selected: {selected_name}", width=300)
        prediction, recommendation, processed_preview, used_invert = run_prediction(
            selected_image,
            auto_invert,
            force_invert,
        )
        with st.expander("Model input preview (28x28)"):
            st.image(processed_preview, caption=f"Preprocessed, inverted={used_invert}", width=170)
        render_results(prediction, recommendation)
