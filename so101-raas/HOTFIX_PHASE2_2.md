# Phase 2.2 hotfix

Fixes the live digital-twin dashboard on Streamlit versions whose `st.iframe` does not accept `scrolling=`.

Changes:
- renders the MJPEG MuJoCo stream with a browser `<img>` element instead of `st.iframe`;
- distinguishes API connection errors from dashboard rendering errors;
- prints a worker completion summary after every real job;
- adds `scripts/check_last_job.ps1` to inspect the latest RaaS job and replay URL.

No dependency changes are required.
