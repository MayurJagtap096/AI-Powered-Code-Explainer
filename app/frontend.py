import streamlit as st
from backend import CodeExplainerBackend

st.set_page_config(
    page_title="Code Insight Pro", 
    page_icon="📂",
    layout="wide"
)


@st.cache_resource
def init_backend():
    return CodeExplainerBackend()

backend = init_backend()

if "optimized_output" not in st.session_state:
    st.session_state.optimized_output = None

st.title("📂 AI Code File Explainer")
st.markdown("Upload a `.py` or `.js` file to get an instant **architectural breakdown** and plain-English explanation.")

uploaded_file = st.file_uploader("Choose a code file", type=["py", "js"], label_visibility="collapsed")


MAX_LINES = 100


if uploaded_file is not None:
    content = uploaded_file.getvalue().decode("utf-8")
    line_count = content.count("\n") + 1

    if line_count > MAX_LINES:
        st.warning(
            f"⚠️ This file has **{line_count} lines**. "
            f"Code optimization is limited to files with **{MAX_LINES} lines or fewer** "
            "to avoid incomplete or corrupted outputs."
        )
    
    with st.spinner("Analyzing code structure..."):
        result = backend.process_file(content, uploaded_file.name)
        
        if result["success"]:
            st.divider()
            
            # --- Results Layout ---
            col1, col2 = st.columns([0.5, 0.5], gap="small")
            
            with col1:
                with st.container(border=True):
                    st.markdown("### 🛠️ Architecture")
                    st.caption(f"Language detected: **{result['language']}**")
                    st.json(result["metadata"])
                
            with col2:
                with st.container(border=True):
                    st.markdown("### 📝 Explanation")
                    # Using a clean markdown block instead of st.info for better font control
                    st.markdown(result["explanation"])
                    if line_count <= MAX_LINES:
                        if st.button("✨ Get Optimized Version", use_container_width=True):
                            with st.spinner("Refactoring code..."):
                                opt_result = backend.optimize_code(content, result["language"])
                                if opt_result["success"]:
                                    st.session_state.optimized_output = opt_result["optimized"]
                                else:
                                    st.error(opt_result["error"])
                    else:
                        st.info("🔒 Optimization disabled for large files. Please split the file into smaller modules.")


            if st.session_state.optimized_output:
                st.divider()
                st.markdown("### ✨ Optimized Code Ready")

                file_ext = "py" if result["language"] == "Python" else "js"
                optimized_filename = f"optimized_{uploaded_file.name}"

                st.download_button(
                    label="⬇️ Download Optimized Code",
                    data=st.session_state.optimized_output,
                    file_name=optimized_filename,
                    mime="text/plain",
                    use_container_width=True
                )

else:
    st.info("Please upload a file to begin analysis.")