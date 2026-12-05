import requests
import streamlit as st

API = "http://127.0.0.1:8000"   # address of the FastAPI service

st.set_page_config(page_title="Who is speaking?", page_icon="🎙️")
st.title("🎙️ Who is speaking?")

# Stop early with a clear message if the API is not running
try:
    requests.get(f"{API}/health", timeout=2)
except requests.exceptions.ConnectionError:
    st.error("Cannot reach the API. Start it first:  uvicorn api:app --reload")
    st.stop()

tab_live, tab_register = st.tabs(["Live", "Register person"])


# ------------------------------------------------------------------
# TAB 1: LIVE
# ------------------------------------------------------------------
with tab_live:
    threshold = st.slider("Match threshold (higher = stricter)", 0.2, 0.9, 0.5, 0.05)

    col1, col2 = st.columns(2)
    if col1.button("▶️ Start listening", use_container_width=True):
        r = requests.post(f"{API}/live/start", params={"threshold": threshold})
        if r.status_code != 200:
            st.error(r.json()["detail"])
    if col2.button("⏹️ Stop", use_container_width=True):
        requests.post(f"{API}/live/stop")

    # This block re-runs by itself every 1 second
    @st.fragment(run_every=1)
    def live_panel():
        data = requests.get(f"{API}/live/status").json()

        if not data["running"]:
            st.info("Not listening. Press 'Start listening'.")
            return

        st.caption("Listening... 🔴")
        st.markdown(f"# {data['speaker']}")
        st.write(f"Score: **{data['score']}**")

        if data["history"]:
            st.subheader("Recent")
            st.table(list(reversed(data["history"])))

    live_panel()


# ------------------------------------------------------------------
# TAB 2: REGISTER
# ------------------------------------------------------------------
with tab_register:
    st.write("Type a name, press the button, then talk normally until the recording ends.")

    name = st.text_input("Name")
    seconds = st.slider("Recording length (seconds)", 9, 30, 15)

    if st.button("🔴 Record and register"):
        if not name.strip():
            st.warning("Please enter a name.")
        else:
            with st.spinner(f"Recording {name} for {seconds} seconds... speak now!"):
                r = requests.post(
                    f"{API}/enroll-mic/{name.strip()}",
                    params={"seconds": seconds},
                    timeout=seconds + 60,
                )
            if r.status_code == 200:
                st.success(r.json()["message"])
            else:
                st.error(r.json()["detail"])

    st.divider()
    st.subheader("Registered people")
    speakers = requests.get(f"{API}/speakers").json()["speakers"]
    if not speakers:
        st.write("Nobody yet.")
    for person in speakers:
        c1, c2 = st.columns([4, 1])
        c1.write(person)
        if c2.button("Delete", key=f"del_{person}"):
            requests.delete(f"{API}/speakers/{person}")
            st.rerun()