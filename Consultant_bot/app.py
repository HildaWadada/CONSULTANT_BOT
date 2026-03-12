"""
Tech Career Consultant Bot- Streamlit Application
Features: Auth, ChromaDB memory, Multi-model (OpenAI/Google),
          Fine-tuning manager, Multi-language (8 languages)
"""

import json
import streamlit as st
from datetime import datetime

st.set_page_config(
    page_title="Tech Career Consultant Bot",
    layout="wide",
    initial_sidebar_state="expanded",
)

from utils.config import config, validate_user_input, sanitize_input
from utils.auth import (register_user, login_user, validate_session,
                         logout_user, get_profile, update_profile,
                         update_user_stats, get_user_stats_db)
from utils.personalization import (get_conversation_history, get_user_stats_chroma,
                                    get_user_preferences, delete_user_memory,
                                    save_session, get_sessions, delete_session,
                                    auto_title_session)
from utils.model_manager import (PROVIDERS, get_models_for_provider,
                                  validate_key_for_provider, DEFAULT_PROVIDER, DEFAULT_MODEL)
from utils.language_manager import t, get_language_options, LANGUAGES, is_rtl
from utils.fine_tuning import (generate_training_data, upload_training_file,
                                start_fine_tuning_job, check_fine_tuning_status,
                                list_fine_tuned_models, TRAINING_FILE)
from utils.ab_testing import (STRATEGIES, get_active_strategy, set_active_strategy,
                               get_strategy_stats, get_best_strategy,
                               set_ab_mode, get_ab_config, get_recent_experiments)
from utils.kb_updater import (check_for_changes, get_kb_files, get_kb_summary,
                               add_file_to_kb, remove_file_from_kb,
                               set_auto_enabled, get_update_log)
from chatbot import CareerConsultantBot


# ─────────────────────────────────────────────────────────────────────────────
# Styles
# ─────────────────────────────────────────────────────────────────────────────
def inject_styles(rtl: bool = False):
    direction = "rtl" if rtl else "ltr"
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display:ital@0;1&family=JetBrains+Mono:wght@400;500&display=swap');
    html, body, [class*="css"] {{ font-family:'DM Sans',sans-serif; direction:{direction};color:#000000;}}
    .stApp {{ background:#bae6fd; min-height:100vh; }}
    [data-testid="stSidebar"] {{ background:linear-gradient(180deg,#bae6fd 0%,#111827 100%);
        border-right:1px solid rgba(99,179,237,0.15); }}

    /* Auth */
    .auth-card {{ background:#ffffff; border:3px solid #0284c7; 
     border-radius:20px; padding:2.5rem;
     max-width:440px; margin:3rem auto; 
     box-shadow:0 8px 32px rgba(2,132,199,0.3); }}
    .auth-logo {{ text-align:center; font-size:3rem; margin-bottom:0.5rem; }}
    .auth-title {{ font-family:'DM Serif Display',serif; font-size:1.8rem; font-weight:700;
        background:linear-gradient(135deg,#63b3ed,#90cdf4); -webkit-background-clip:text;
        -webkit-text-fill-color:transparent; text-align:center; margin-bottom:0.3rem; }}
    .auth-subtitle {{ color:#000000; font-size:0.85rem; text-align:center; margin-bottom:1.5rem; font-weight:600; }}
    

    /* Header */
    .app-header {{ text-align:center; padding:1.5rem 0 1rem;color:#0284c7;
        border-bottom:1px solid rgba(99,179,237,0.1); margin-bottom:1.2rem; }}
    .app-title {{ font-family:'DM Serif Display',serif; font-size:2.4rem;
        color:#000000; margin:0; }}
    .app-subtitle {{ color:#000000; font-size:0.88rem; margin-top:0.4rem; }}

    /* User badge */
    .user-badge {{ display:flex; align-items:center; gap:0.6rem;
        color:#0284c7; border:1px solid rgba(99,179,237,0.2);
        border-radius:12px; padding:0.6rem 1rem; margin-bottom:1rem; }}
    .user-avatar {{ width:36px; height:36px; border-radius:50%;
        background:linear-gradient(135deg,#4299e1,#63b3ed);
        display:flex; align-items:center; justify-content:center;
        font-size:1rem; font-weight:600; color:white; flex-shrink:0; }}
    .user-name {{ font-weight:600; color:#000000; font-size:0.9rem; }}
    .user-role {{ color:#000000; font-size:0.75rem; }}

/* Chat */
    .chat-message {{ padding:1.1rem 1.4rem; border-radius:16px; margin-bottom:0.8rem;
        animation:fadeIn 0.3s ease; line-height:1.7; }}
    @keyframes fadeIn {{ from{{opacity:0;transform:translateY(10px)}} to{{opacity:1;transform:translateY(0)}} }}
    .user-message {{ background:#ffffff;
        border:1px solid rgba(99,179,237,0.25); margin-left:8%; border-bottom-right-radius:4px; }}
    .assistant-message {{ background:linear-gradient(135deg,rgba(17,24,39,0.9),rgba(13,20,38,0.95));
        border:1px solid rgba(99,179,237,0.1); margin-right:4%; border-bottom-left-radius:4px; }}
    .message-header {{ display:flex; align-items:center; gap:0.5rem; margin-bottom:0.5rem;
        font-size:0.78rem; font-weight:600; letter-spacing:0.05em; }}
    .user-header {{ color:#1A2335; }} .bot-header {{ color:#10b981; }}
    .user-message .message-content {{ color:#1A2335; font-size:0.93rem; }}
    .assistant-message .message-content {{ color:#e2e8f0; font-size:0.93rem; }}
    .message-timestamp {{ font-size:0.68rem; color:#374151; margin-top:0.4rem; text-align:right; }}
    .source-chip {{ display:inline-block; background:#1A2335;
        border:1px solid rgba(99,179,237,0.2); color:#e2e8f0;
        padding:0.18rem 0.55rem; border-radius:20px; font-size:0.7rem;
        margin:0.1rem; font-family:'JetBrains Mono',monospace; }}

    /* Model badge */
    .model-badge {{ display:inline-block; background:rgba(99,179,237,0.08);
        border:1px solid rgba(99,179,237,0.2); color:#90cdf4;
        padding:0.15rem 0.6rem; border-radius:20px; font-size:0.7rem;
        font-family:'JetBrains Mono',monospace; margin-bottom:0.4rem; }}
    .memory-badge {{ display:inline-block; background:rgba(139,92,246,0.1);
        border:1px solid rgba(139,92,246,0.25); color:#a78bfa;
        padding:0.15rem 0.6rem; border-radius:20px; font-size:0.7rem; margin-bottom:0.4rem; }}

    /* Cards */
    .stat-card {{ background:rgba(17,24,39,0.6); border:1px solid rgba(99,179,237,0.1);
        border-radius:10px; padding:0.7rem 1rem; text-align:center; }}
    .stat-value {{ font-family:'DM Serif Display',serif; font-size:1.4rem; color:#63b3ed; }}
    .stat-label {{ font-size:0.68rem; color:#475569; text-transform:uppercase; letter-spacing:0.1em; }}
    .provider-card {{ background:rgba(17,24,39,0.5); border:1px solid rgba(99,179,237,0.12);
        border-radius:10px; padding:0.8rem 1rem; margin-bottom:0.5rem; }}
   .source-chip {{ display:inline-block; background:#1A2335;
        border:1px solid rgba(99,179,237,0.2); color:##1A2335;
        padding:0.18rem 0.55rem; border-radius:20px; font-size:0.7rem;
        margin:0.1rem; font-family:'JetBrains Mono',monospace; }}
        
    .tool-card {{ background:rgba(16,185,129,0.05); border:1px solid #0284c7;
        border-radius:8px; padding:0.7rem 1rem; margin-top:0.4rem; }}

    /* Fine-tuning */
    .ft-card {{ background:rgba(251,191,36,0.05); border:1px solid rgba(251,191,36,0.2);
        border-radius:10px; padding:1rem; margin-bottom:0.8rem; }}

    /* Buttons / inputs */
    .stTabs [data-baseweb="tab"] {{ font-weight:700; font-size:1rem; color:#000000;}}
    [data-testid="stExpander"] summary {{ color:#1A2335 !important; }}
    [data-testid="stExpander"] summary:hover {{ background:none !important; color:#1A2335 !important; }}
    .stTextInput label {{ color:#000000 !important; font-weight:700 !important; }}
    .stButton > button:hover {{ border-color:rgba(99,179,237,0.5); color:#0284c7; transform:translateY(-1px); }}
    [data-testid="stBaseButton-secondary"]:hover {{ background:#bae6fd !important; border-color:#bae6fd !important; color:#1A2335 !important; transform:none !important; }}
    .stTextInput > div > div > input, .stTextArea > div > div > textarea {{
        background:#ffffff !important;
        color:#000000 !important; border-radius:8px !important; }}
    .stTextArea > div > div > textarea::placeholder {{
        color:#94a3b8 !important; opacity:1 !important; }}
    hr {{ border-color:rgba(99,179,237,0.1) !important; }}
    #MainMenu{{visibility:hidden}} footer{{visibility:hidden}}
    small {{ display:none !important; }}
    [data-testid="InputInstructions"] {{ display:none !important; }}
    </style>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
def init_session():
    defaults = {
        "session_token": None, "current_user": None, "user_profile": {},
        "messages": [], "bot": None, "bot_initialized": False,
        # Keys per provider
        "api_keys": {
            "openai":    config.OPENAI_API_KEY    or "",
            "google":    config.GOOGLE_API_KEY    or "",
        },
        # Model selection
        "selected_provider": DEFAULT_PROVIDER,
        "selected_model":    DEFAULT_MODEL,
        # Language
        "language": "en",
        # Display toggles
        "show_sources": True, "show_tools": True,
        "show_costs": False,  "show_rag": False,
        # Fine-tuning state
        "ft_job_id": None, "ft_file_id": None,
        # KB prompt pagination
        "kb_prompt_page": 0,
        # Auto-connect flag
        "auto_connected": False,
        # Current session tracking
        "current_session_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Auto-restore session
    if not st.session_state.session_token and st.query_params.get("token"):
        st.session_state.session_token = st.query_params["token"]
    if st.session_state.session_token and not st.session_state.current_user:
        user = validate_session(st.session_state.session_token)
        if user:
            st.session_state.current_user  = user
            st.session_state.user_profile  = get_profile(user["id"])
        else:
            st.session_state.session_token = None

    # Auto-connect bot if API key found and user is logged in
    if (st.session_state.current_user
            and not st.session_state.bot_initialized
            and not st.session_state.auto_connected):
        from utils.config import config as _cfg
        key = _cfg.OPENAI_API_KEY or ""
        if key:
            st.session_state.api_keys["openai"] = key
            st.session_state.auto_connected = True
            try:
                _bot = CareerConsultantBot(
                    provider=st.session_state.selected_provider,
                    model_id=st.session_state.selected_model,
                    api_key=key, openai_key=key)
                _bot.set_language(st.session_state.language)
                _bot.set_user(st.session_state.current_user["id"],
                              st.session_state.user_profile)
                ok, _ = _bot.initialize()
                if ok:
                    st.session_state.bot             = _bot
                    st.session_state.bot_initialized = True
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# Auth page
# ─────────────────────────────────────────────────────────────────────────────
def render_auth_page():
    lang = st.session_state.get("language", "en")
    _, col, _ = st.columns([1, 2, 1])
    with col:
        st.markdown(f"""
        <div class="auth-card">
            <div class="auth-logo"></div>
            <div class="auth-title">Tech Career Consultant Bot</div>
            <div class="auth-subtitle">Your personalized AI career consultant</div>
        </div>""", unsafe_allow_html=True)

        tab1, tab2 = st.tabs([f"🔐 {t('login', lang)}", f"✨ {t('register', lang)}"])

        with tab1:
            with st.container(border=True):
               username = st.text_input(t("username", lang), key="login_user")
               password = st.text_input(t("password", lang), type="password", key="login_pass")
               if st.button(f"→ {t('login', lang)}", use_container_width=True):
                  if not username or not password:
                    st.error("Please fill in all fields.")
                  else:
                    ok, msg, token = login_user(username, password)
                    if ok:
                        st.session_state.session_token = token
                        user = validate_session(token)
                        st.session_state.current_user = user
                        st.session_state.user_profile = get_profile(user["id"])
                        st.query_params["token"] = token
                        st.rerun()
                    else:
                        st.error(msg)

        with tab2:
            with st.container(border=True):
                new_user  = st.text_input(t("username", lang),  key="reg_user")
                new_email = st.text_input(t("email",    lang),  key="reg_email")
                new_pw    = st.text_input(t("password", lang),  type="password", key="reg_pass",
                                       placeholder="e.g. MyPass123")
                new_pw2   = st.text_input("Confirm Password",   type="password", key="reg_pass2")

            # Live password requirements checklist
            if new_pw:
                has_len    = len(new_pw) >= 8
                has_letter = bool(__import__('re').search(r"[A-Za-z]", new_pw))
                has_number = bool(__import__('re').search(r"[0-9]", new_pw))
                def req(ok, label):
                    color = "#10b981" if ok else "#ef4444"
                    icon  = "✓" if ok else "✗"
                    return f'<span style="color:{color};font-size:0.78rem">{icon} {label}</span>'
                st.markdown(
                    req(has_len,    "At least 8 characters") + "&nbsp;&nbsp;" +
                    req(has_letter, "Contains a letter")     + "&nbsp;&nbsp;" +
                    req(has_number, "Contains a number"),
                    unsafe_allow_html=True
                )

            if st.button(f"→ {t('register', lang)}", use_container_width=True):
                if not all([new_user, new_email, new_pw, new_pw2]):
                    st.error("Please fill in all fields.")
                elif new_pw != new_pw2:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = register_user(new_user, new_email, new_pw)
                    st.success(msg) if ok else st.error(msg)

        # Language selector on auth page
        st.divider()
        lang_opts  = get_language_options()
        lang_codes = [c for c, _ in lang_opts]
        lang_labels= [l for _, l in lang_opts]
        idx = lang_codes.index(lang) if lang in lang_codes else 0
        chosen = st.selectbox("🌍 Language", lang_labels, index=idx, key="auth_lang")
        new_code = lang_codes[lang_labels.index(chosen)]
        if new_code != st.session_state.language:
            st.session_state.language = new_code
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Bot init
# ─────────────────────────────────────────────────────────────────────────────
def initialize_bot():
    provider = st.session_state.selected_provider
    model_id = st.session_state.selected_model
    keys     = st.session_state.api_keys
    lang     = st.session_state.language

    with st.spinner(f"🔧 Connecting to {PROVIDERS[provider]['display_name']} / {model_id}..."):
        bot = CareerConsultantBot(
            provider=provider,
            model_id=model_id,
            api_key=keys.get(provider, ""),
            openai_key=keys.get("openai", ""),
        )
        bot.set_language(lang)
        if st.session_state.current_user:
            bot.set_user(st.session_state.current_user["id"], st.session_state.user_profile)

        ok, msg = bot.initialize()
        if ok:
            st.session_state.bot             = bot
            st.session_state.bot_initialized = True
        else:
            st.session_state.bot_initialized = False
    return ok, msg


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar():
    lang    = st.session_state.language
    user    = st.session_state.current_user
    profile = st.session_state.user_profile

    with st.sidebar:
        # User badge
        avatar  = user["username"][0].upper()
        name    = profile.get("full_name") or user["username"]
        role    = profile.get("current_role") or "Career Explorer"
        st.markdown(f"""
        <div class="user-badge">
            <div class="user-avatar">{avatar}</div>
            <div><div class="user-name">{name}</div><div class="user-role">{role}</div></div>
        </div>""", unsafe_allow_html=True)

        if st.button(t("logout", lang), use_container_width=True):
            logout_user(st.session_state.session_token)
            for k in ["session_token","current_user","user_profile","bot","messages"]:
                st.session_state[k] = None if k not in ("messages",) else []
            st.session_state.bot_initialized = False
            st.query_params.clear()
            st.rerun()

        st.divider()

        # ── Language selector ────────────────────────────────────────────────
        st.markdown(f"### {t('language', lang)}")
        lang_opts   = get_language_options()
        lang_codes  = [c for c, _ in lang_opts]
        lang_labels = [l for _, l in lang_opts]
        idx = lang_codes.index(lang) if lang in lang_codes else 0
        chosen = st.selectbox("Language", lang_labels, index=idx, label_visibility="collapsed")
        new_lang = lang_codes[lang_labels.index(chosen)]
        if new_lang != lang:
            st.session_state.language = new_lang
            if st.session_state.bot:
                st.session_state.bot.set_language(new_lang)
            st.session_state.messages = []
            if st.session_state.bot:
                st.session_state.bot.clear_history()
            st.rerun()

        st.divider()

        # ── Model settings ───────────────────────────────────────────────────
        st.markdown(f"### {t('model_settings', lang)}")

        # Provider selector
        provider_labels = [f"{p['icon']} {p['display_name']}" for p in PROVIDERS.values()]
        provider_ids    = list(PROVIDERS.keys())
        cur_p_idx = provider_ids.index(st.session_state.selected_provider)
        chosen_p  = st.selectbox("Provider", provider_labels, index=cur_p_idx, label_visibility="collapsed")
        new_provider = provider_ids[provider_labels.index(chosen_p)]
        if new_provider != st.session_state.selected_provider:
            st.session_state.selected_provider = new_provider
            models = get_models_for_provider(new_provider)
            st.session_state.selected_model = models[0]["id"] if models else DEFAULT_MODEL
            st.session_state.bot_initialized = False

        # Model selector for chosen provider
        models     = get_models_for_provider(st.session_state.selected_provider)
        model_labels = [f"{m['label']}  (ctx {m['context']//1000}K)" for m in models]
        model_ids    = [m["id"] for m in models]
        cur_m_idx = model_ids.index(st.session_state.selected_model) if st.session_state.selected_model in model_ids else 0
        chosen_m  = st.selectbox("Model", model_labels, index=cur_m_idx, label_visibility="collapsed")
        new_model = model_ids[model_labels.index(chosen_m)]
        if new_model != st.session_state.selected_model:
            st.session_state.selected_model  = new_model
            st.session_state.bot_initialized = False

        # Pricing info for selected model
        sel_model_info = next((m for m in models if m["id"] == st.session_state.selected_model), {})
        if sel_model_info:
            st.markdown(f"""
            <div style="font-size:0.72rem;color:#475569;padding:0.4rem;
                background:rgba(17,24,39,0.4);border-radius:6px;margin-top:0.3rem">
                💰 ${sel_model_info['input']}/M input · ${sel_model_info['output']}/M output tokens
            </div>""", unsafe_allow_html=True)

        # API key input — entered once per session, saved in session state
        provider = st.session_state.selected_provider

        # Pre-fill from .env if available
        for _k, _v in [("openai", config.OPENAI_API_KEY),
                        ("google", config.GOOGLE_API_KEY)]:
            if _v and not st.session_state.api_keys.get(_k):
                st.session_state.api_keys[_k] = _v

        pinfo   = PROVIDERS[provider]
        cur_key = st.session_state.api_keys.get(provider, "")
        new_key = st.text_input(
            f"{pinfo['icon']} {pinfo['key_label']}",
            value=cur_key,
            type="password",
            placeholder=f"{pinfo['key_prefix']}...",
            help="Paste your API key here. It stays in memory for this session only."
        )
        if new_key != cur_key:
            st.session_state.api_keys[provider] = new_key
            st.session_state.bot_initialized    = False

        # If using non-OpenAI provider, also need OpenAI key for embeddings
        if provider != "openai":
            oai_cur = st.session_state.api_keys.get("openai", "")
            oai_new = st.text_input(
                "🟢 OpenAI Key (for RAG embeddings)",
                value=oai_cur, type="password", placeholder="sk-..."
            )
            if oai_new != oai_cur:
                st.session_state.api_keys["openai"] = oai_new
                st.session_state.bot_initialized    = False

        c1, c2 = st.columns(2)
        with c1:
            if st.button(t("connect", lang), use_container_width=True):
                active_key = st.session_state.api_keys.get(provider, "")
                if not active_key or len(active_key) < 10:
                    st.error("Please paste your API key above first.")
                else:
                    ok, msg = initialize_bot()
                    st.success(msg) if ok else st.error(msg)
                    if ok: st.rerun()
        with c2:
            if st.button(t("clear_chat", lang), use_container_width=True):
                st.session_state.messages = []
                if st.session_state.bot: st.session_state.bot.clear_history()
                st.rerun()

        status_ok = st.session_state.bot_initialized
        sc = "#10b981" if status_ok else "#ef4444"
        st.markdown(f'<span style="color:{sc};font-size:0.78rem;font-weight:600">'
                    f'{t("online" if status_ok else "offline", lang)}</span>', unsafe_allow_html=True)

        st.divider()

        # ── Profile ──────────────────────────────────────────────────────────
        st.markdown(f"### {t('my_profile', lang)}")
        with st.expander("Edit Profile", expanded=not bool(profile.get("current_role"))):
            with st.form("profile_form"):
                full_name = st.text_input(t("username", lang), value=profile.get("full_name",""))
                TECH_ROLES = [
                    "","Software Engineer","Frontend Engineer","Backend Engineer",
                    "Full Stack Engineer","Mobile Developer","iOS Developer","Android Developer",
                    "Data Scientist","Data Analyst","Data Engineer","ML Engineer",
                    "AI Researcher","Cloud Engineer","DevOps Engineer","SRE",
                    "Cybersecurity Analyst","Network Engineer","Database Administrator",
                    "QA Engineer","Product Manager","UX/UI Designer","IT Support",
                    "Systems Administrator","Blockchain Developer","Embedded Systems Engineer",
                    "Solutions Architect","CTO","Tech Lead","Engineering Manager",
                ]
                cur_val = profile.get("current_role","")
                cur_idx = TECH_ROLES.index(cur_val) if cur_val in TECH_ROLES else 0
                cur_role = st.selectbox(t("current_role", lang), TECH_ROLES, index=cur_idx)

                tgt_val = profile.get("target_role","")
                tgt_idx = TECH_ROLES.index(tgt_val) if tgt_val in TECH_ROLES else 0
                tgt_role = st.selectbox(t("target_role", lang), TECH_ROLES, index=tgt_idx)

                yrs       = st.number_input(t("years_exp",  lang), value=int(profile.get("years_experience") or 0), min_value=0, max_value=50)
                loc       = st.text_input(t("location", 
                    lang), value=profile.get("location",""))
                
                IT_SKILLS = [
                    "Python","JavaScript","TypeScript","Java","C++","C#","Go","Rust","Swift","Kotlin",
                    "React","Angular","Vue.js","Node.js","Django","FastAPI","Flask","Spring Boot",
                    "SQL","PostgreSQL","MySQL","MongoDB","Redis","Elasticsearch",
                    "AWS","Azure","Google Cloud","Docker","Kubernetes","Terraform","Ansible",
                    "Git","Linux","Bash","PowerShell",
                    "Machine Learning","Deep Learning","TensorFlow","PyTorch","Pandas","NumPy",
                    "Data Analysis","Data Visualization","Power BI","Tableau",
                    "Cybersecurity","Networking","REST APIs","GraphQL","Microservices",
                    "Agile","Scrum","Jira","CI/CD","Jenkins","GitHub Actions",
                    "React Native","Flutter","Figma","UX Design",
                ]
                existing_skills = [s.strip() for s in (profile.get("skills","") or "").split(",") if s.strip()]
                selected_skills = st.multiselect(t("skills", lang), IT_SKILLS, default=[s for s in existing_skills if s in IT_SKILLS])
                skills = ", ".join(selected_skills)
                if st.form_submit_button(t("save_profile", lang), use_container_width=True):
                    ok, msg = update_profile(user["id"], full_name=full_name, current_role=cur_role,
                                              target_role=tgt_role, years_experience=yrs,
                                              location=loc, industry="Technology", skills=skills,)
                    TECH_KEYWORDS = [
                        "engineer","developer","programmer","analyst","scientist","architect",
                        "devops","sre","cloud","data","ml","ai","machine learning","software",
                        "frontend","backend","fullstack","full stack","mobile","ios","android",
                        "cyber","security","network","database","dba","qa","tester","testing",
                        "product","scrum","agile","manager","lead","director","cto","ciso",
                        "it ","tech","digital","web","ux","ui","designer","consultant",
                        "blockchain","embedded","hardware","systems","infrastructure",
                        "support","helpdesk","administrator","sysadmin","research"
                    ]
                    def is_tech_role(role):
                        if not role:
                            return True
                        return any(kw in role.lower() for kw in TECH_KEYWORDS)

                    if not is_tech_role(cur_role):
                        st.error(f"❌ '{cur_role}' doesn't appear to be a tech role. This app supports tech-oriented roles only (e.g. Software Engineer, Data Scientist, DevOps Engineer).")
                    elif not is_tech_role(tgt_role):
                        st.error(f"❌ '{tgt_role}' doesn't appear to be a tech role. This app supports tech-oriented roles only (e.g. Software Engineer, Data Scientist, DevOps Engineer).")
                    else:
                        ok, msg = update_profile(user["id"], full_name=full_name, current_role=cur_role,
                                                  target_role=tgt_role, years_experience=yrs,
                                                  location=loc, industry="Technology", skills=skills,)
                        if ok:
                            st.session_state.user_profile = get_profile(user["id"])
                            if st.session_state.bot:
                                st.session_state.bot.set_user(user["id"], st.session_state.user_profile)
                            st.success(msg)
                        else: st.error(msg)

        st.divider()

        # ── Fine-tuning panel ─────────────────────────────────────────────────
        st.markdown(f"### {t('fine_tuning', lang)}")
        with st.expander("Fine-tune a custom model", expanded=False):
            st.markdown("""
            <div class="ft-card">
                <div style="color:#fbbf24;font-size:0.8rem;font-weight:600">What is fine-tuning?</div>
                <div style="color:#64748b;font-size:0.75rem;margin-top:0.3rem">
                Train a custom GPT on 8 expert career Q&A examples. The resulting model
                gives faster, more consistent, domain-specific answers and costs less per query.
                </div>
            </div>""", unsafe_allow_html=True)

            oai_key = st.session_state.api_keys.get("openai","")

            # Step 1: Generate training data
            if st.button("1️⃣ Generate Training Data", use_container_width=True):
                ok, msg = generate_training_data()
                st.success(msg) if ok else st.error(msg)

            # Step 2: Upload
            if st.button("2️⃣ Upload to OpenAI", use_container_width=True):
                if not oai_key:
                    st.error("OpenAI API key required.")
                else:
                    ok, msg, file_id = upload_training_file(oai_key)
                    if ok:
                        st.session_state.ft_file_id = file_id
                        st.success(msg)
                    else: st.error(msg)

            # Step 3: Start fine-tune
            ft_base = st.selectbox("Base model", ["gpt-4o-mini-2024-07-18", "gpt-3.5-turbo-0125"])
            if st.button("3️⃣ Start Fine-Tuning", use_container_width=True):
                if not st.session_state.ft_file_id:
                    st.error("Upload training file first (Step 2).")
                elif not oai_key:
                    st.error("OpenAI API key required.")
                else:
                    ok, msg, job_id = start_fine_tuning_job(oai_key, st.session_state.ft_file_id, ft_base)
                    if ok:
                        st.session_state.ft_job_id = job_id
                        st.success(msg)
                    else: st.error(msg)

            # Step 4: Check status
            job_id_input = st.text_input("Job ID (to check status)",
                                          value=st.session_state.ft_job_id or "",
                                          placeholder="ftjob-...")
            if st.button("4️⃣ Check Status", use_container_width=True):
                if not job_id_input:
                    st.error("Enter a job ID.")
                elif not oai_key:
                    st.error("OpenAI API key required.")
                else:
                    status_msg, model_id = check_fine_tuning_status(oai_key, job_id_input)
                    st.info(status_msg)
                    if model_id:
                        st.success(f"✅ Add to your .env:\nOPENAI_MODEL={model_id}")

            # List completed models
            if st.button("📋 List My Fine-Tuned Models", use_container_width=True):
                if not oai_key:
                    st.error("OpenAI API key required.")
                else:
                    models_list = list_fine_tuned_models(oai_key)
                    if not models_list:
                        st.info("No completed fine-tuned models yet.")
                    for m in models_list:
                        st.markdown(f"""
                        <div class="ft-card" style="font-size:0.78rem">
                            <div style="color:#fbbf24;font-weight:600">{m['model_id']}</div>
                            <div style="color:#64748b">Base: {m['base']} · Created: {m['created']}</div>
                        </div>""", unsafe_allow_html=True)

        st.divider()

        # ════════════════════════════════════════════════════════════════════
        # ── RAG Strategy (A/B Testing) ───────────────────────────────────
        # ════════════════════════════════════════════════════════════════════
        st.markdown(f"### {t('rag_strategy', lang)}")
        with st.expander("A/B Testing & Strategy Picker", expanded=False):
            cfg          = get_ab_config()
            active_strat = get_active_strategy()
            ab_mode      = cfg.get("mode", "manual")

            st.markdown(
                '<div style="font-size:0.75rem;color:#64748b;margin-bottom:0.6rem">'
                'Compare retrieval strategies and pick the best one for your knowledge base.</div>',
                unsafe_allow_html=True)

            # Mode toggle
            mode_choice = st.radio("Mode", ["Manual", "Auto (random assignment)"],
                                   index=0 if ab_mode == "manual" else 1,
                                   horizontal=True, label_visibility="collapsed")
            new_mode = "manual" if mode_choice == "Manual" else "auto"
            if new_mode != ab_mode:
                set_ab_mode(new_mode)

            if ab_mode == "manual":
                # Strategy selector
                strat_labels = [f"{v['icon']} {v['name']}" for v in STRATEGIES.values()]
                strat_ids    = list(STRATEGIES.keys())
                cur_idx      = strat_ids.index(active_strat) if active_strat in strat_ids else 0
                chosen_label = st.selectbox("Active Strategy", strat_labels,
                                            index=cur_idx, label_visibility="collapsed")
                chosen_id = strat_ids[strat_labels.index(chosen_label)]
                if chosen_id != active_strat:
                    set_active_strategy(chosen_id)
                    if st.session_state.bot:
                        st.rerun()

                # Description of selected strategy
                desc = STRATEGIES[chosen_id]["description"]
                st.markdown(
                    f'<div style="font-size:0.75rem;color:#64748b;padding:0.4rem 0.6rem;'
                    f'background:rgba(17,24,39,0.4);border-radius:6px">{desc}</div>',
                    unsafe_allow_html=True)

            # Stats table
            stats = get_strategy_stats()
            if stats:
                st.markdown("**Performance (all time)**")
                for s in stats:
                    is_active = s["strategy"] == get_active_strategy()
                    border    = f"2px solid {s['color']}" if is_active else f"1px solid rgba(99,179,237,0.1)"
                    fb        = f"{s['fb_rate']}%" if s["fb_rate"] is not None else "—"
                    st.markdown(
                        f'<div style="border:{border};border-radius:8px;padding:0.5rem 0.8rem;'
                        f'margin-bottom:0.3rem;background:rgba(17,24,39,0.5)">'
                        f'<span style="color:{s["color"]};font-weight:600">{s["icon"]} {s["name"]}</span>'
                        f'<span style="float:right;font-size:0.72rem;color:#64748b">'
                        f'n={s["n"]} · {s["avg_time_ms"]}ms · {s["avg_sources"]} src · '
                        f'{fb} helpful</span></div>',
                        unsafe_allow_html=True)

                best = get_best_strategy()
                if best:
                    bname = STRATEGIES[best]["name"]
                    st.success(f"Recommended: {STRATEGIES[best]['icon']} {bname} has best composite score")
            else:
                st.caption("No data yet — ask some questions to populate stats.")

        st.divider()

        # ════════════════════════════════════════════════════════════════════
        # ── Knowledge Base Manager ───────────────────────────────────────
        # ════════════════════════════════════════════════════════════════════
        st.markdown(f"### {t('knowledge_base', lang)}")
        kb_sum = get_kb_summary()

        # Status badge
        if kb_sum["reindex_needed"]:
            st.markdown(
                '<div style="background:rgba(251,191,36,0.08);border:1px solid rgba(251,191,36,0.3);'
                'border-radius:8px;padding:0.4rem 0.7rem;font-size:0.78rem;color:#fbbf24;margin-bottom:0.4rem">'
                '⚠️ Knowledge base changed — reconnect to re-index</div>',
                unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div style="background:rgba(16,185,129,0.06);border:1px solid rgba(16,185,129,0.2);'
                f'border-radius:8px;padding:0.4rem 0.7rem;font-size:0.78rem;color:#6ee7b7;margin-bottom:0.4rem">'
                f'✅ {kb_sum["total_files"]} files · {kb_sum["total_size_mb"]} MB · indexed</div>',
                unsafe_allow_html=True)

        with st.expander("Manage Files & Auto-Update", expanded=False):
            # File list
            kb_files = get_kb_files()
            if kb_files:
                st.markdown("**Files in knowledge base:**")
                for f in kb_files:
                    icon = "📄" if f["ext"] == ".pdf" else "📝"
                    c1f, c2f = st.columns([4, 1])
                    with c1f:
                        st.markdown(
                            f'<div style="font-size:0.78rem;color:#94a3b8;padding:0.2rem 0">'
                            f'{icon} {f["name"]} <span style="color:#475569">({f["size_str"]} · {f["modified"]})</span></div>',
                            unsafe_allow_html=True)
                    with c2f:
                        if st.button("🗑️", key=f"rm_{f['name']}", help=f"Remove {f['name']}"):
                            ok, msg = remove_file_from_kb(f["name"])
                            st.success(msg) if ok else st.error(msg)
                            st.rerun()
            else:
                st.caption("No files in knowledge base yet.")

            st.divider()

            # Upload new file
            st.markdown("**Add a new PDF to knowledge base:**")
            uploaded = st.file_uploader("Upload PDF", type=["pdf","txt"],
                                        label_visibility="collapsed", key="kb_upload")
            if uploaded and st.button("➕ Add to Knowledge Base", use_container_width=True):
                import tempfile, os as _os
                with tempfile.NamedTemporaryFile(delete=False, suffix=_os.path.splitext(uploaded.name)[1]) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = tmp.name
                ok, msg = add_file_to_kb(tmp_path)
                _os.unlink(tmp_path)
                # Rename to original filename in KB
                kb_dest = _os.path.join("knowledge_base", uploaded.name)
                if _os.path.exists(kb_dest.replace(uploaded.name, _os.path.basename(tmp_path))):
                    pass
                st.success(msg) if ok else st.error(msg)

            st.divider()

            # Manual check + auto-update settings
            st.markdown("**Auto-update settings:**")
            auto_on = st.toggle("Watch for file changes automatically",
                                value=kb_sum["auto_enabled"], key="kb_auto_toggle")
            if auto_on != kb_sum["auto_enabled"]:
                set_auto_enabled(auto_on, interval_hours=24)

            if st.button("🔄 Check for Changes Now", use_container_width=True):
                with st.spinner("Scanning knowledge base..."):
                    report = check_for_changes()
                if report["needs_reindex"]:
                    added   = len(report["added"])
                    removed = len(report["removed"])
                    changed = len(report["modified"])
                    st.warning(f"Changes detected: +{added} added, -{removed} removed, "
                               f"~{changed} modified. Reconnect the bot to re-index.")
                else:
                    st.success(f"All {report['total_files']} files up to date.")

            # Update history
            log = get_update_log()
            history = log.get("history", [])[-5:]
            if history:
                st.markdown("**Recent index events:**")
                for h in reversed(history):
                    st.markdown(
                        f'<div style="font-size:0.72rem;color:#475569;padding:0.15rem 0">'
                        f'📦 {h.get("at","")[:16]} — {h.get("files",0)} files, '
                        f'{h.get("chunks",0)} chunks</div>',
                        unsafe_allow_html=True)

        st.divider()

        # ── Display toggles ───────────────────────────────────────────────────
        st.markdown(f"### {t('display', lang)}")
        st.session_state.show_sources = st.toggle(t("sources",    lang), value=st.session_state.show_sources)
        st.session_state.show_tools   = st.toggle(t("tools_used", lang), value=st.session_state.show_tools)
        st.session_state.show_costs   = st.toggle("💸 Show Costs",       value=st.session_state.show_costs)
        st.session_state.show_rag     = st.toggle("🔍 Show RAG Queries", value=st.session_state.show_rag)

        st.divider()

        # ── Conversation History ──────────────────────────────────────────────
        st.markdown(f"### {t('conv_history', lang)}")
        sessions = get_sessions(user["id"], limit=15)

        if not sessions:
            st.markdown(
                '<div style="font-size:0.78rem;color:#475569;padding:0.4rem 0">',
                unsafe_allow_html=True)
            st.caption("No saved conversations yet. Start chatting and they'll appear here.")
        else:
            # New chat button
            if st.button(t("new_conversation", lang), use_container_width=True, key="new_chat_btn"):
                if st.session_state.bot:
                    st.session_state.bot.clear_history()
                st.session_state.current_session_id = None
                st.rerun()

            st.markdown(
                '<div style="font-size:0.72rem;color:#475569;margin:0.3rem 0 0.5rem;'
                f'text-transform:uppercase;letter-spacing:0.06em">{t("recent", lang)}</div>',
                unsafe_allow_html=True)

            for sess in sessions:
                ts       = sess["timestamp"][:16].replace("T", " ")
                n_msgs   = sess["message_count"]
                title    = sess["title"] or "Untitled"
                is_active = (sess["session_id"] == st.session_state.current_session_id)
                border   = "rgba(99,179,237,0.5)" if is_active else "rgba(99,179,237,0.1)"
                bg       = "rgba(99,179,237,0.07)" if is_active else "rgba(17,24,39,0.3)"

                col_main, col_del = st.columns([5, 1])
                with col_main:
                    st.markdown(
                        f'<div style="background:{bg};border:1px solid {border};'
                        f'border-radius:8px;padding:0.45rem 0.7rem;margin-bottom:0.25rem;'
                        f'cursor:pointer">'
                        f'<div style="font-size:0.8rem;color:#e2e8f0;font-weight:500;'
                        f'white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{title}</div>'
                        f'<div style="font-size:0.7rem;color:#475569">{ts} · {n_msgs} msgs</div>'
                        f'</div>',
                        unsafe_allow_html=True)
                    if st.button("↩ Resume", key=f"resume_{sess['session_id']}",
                                 use_container_width=True):
                        # Restore the full message history
                        st.session_state.messages = sess["messages"]
                        st.session_state.current_session_id = sess["session_id"]
                        # Reload conversation into bot memory
                        if st.session_state.bot:
                            st.session_state.bot.conversation_history = [
                                {"role": m["role"], "content": m["content"]}
                                for m in sess["messages"]
                                if m["role"] in ("user", "assistant")
                            ][-20:]
                        st.rerun()

                with col_del:
                    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
                    if st.button("🗑", key=f"del_{sess['session_id']}",
                                 help="Delete this conversation"):
                        delete_session(user["id"], sess["session_id"])
                        if st.session_state.current_session_id == sess["session_id"]:
                            st.session_state.messages = []
                            st.session_state.current_session_id = None
                        st.rerun()

        st.divider()

        # ── Stats ─────────────────────────────────────────────────────────────
        st.markdown(f"### {t('session_stats', lang)}")
        db_stats = get_user_stats_db(user["id"])
        cs       = get_user_stats_chroma(user["id"])
        session_queries = st.session_state.bot.session_stats.get("total_queries", 0) if st.session_state.bot else 0
        session_tools   = st.session_state.bot.session_stats.get("tool_calls_made", 0) if st.session_state.bot else 0
        session_cost    = st.session_state.bot.session_stats.get("total_cost_usd", 0.0) if st.session_state.bot else 0.0
        total_queries = db_stats["total_queries"] + session_queries
        total_tools   = db_stats["tool_calls_made"] + session_tools
        total_cost    = db_stats["total_cost_usd"] + session_cost
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f'<div class="stat-card"><div class="stat-value">{total_queries}</div><div class="stat-label">Queries</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-card"><div class="stat-value">{total_tools}</div><div class="stat-label">Tools</div></div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="margin-top:0.5rem">
        <div class="stat-card"><div class="stat-value">${total_cost:.4f}</div><div class="stat-label">Est. Total Cost</div></div>
        </div>
        <div style="margin-top:0.5rem;padding:0.5rem;background:rgba(139,92,246,0.05);
            border:1px solid rgba(139,92,246,0.15);border-radius:8px;font-size:0.75rem;color:#64748b">
            🧠 ChromaDB Memory: {cs.get("memory_entries",0)} entries<br>
            💬 Past conversations: {cs.get("total_conversations",0)}
        </div>""", unsafe_allow_html=True)

        st.divider()

        # ── Export ────────────────────────────────────────────────────────────
        st.markdown(f"### {t('export', lang)}")
        fmt = st.selectbox("Format", ["markdown","json","text"], label_visibility="collapsed")
        if st.button("📥 Export Chat", use_container_width=True):
            if st.session_state.bot and st.session_state.messages:
                content = st.session_state.bot.export_conversation(fmt)
                ext = {"markdown":"md","json":"json","text":"txt"}[fmt]
                st.download_button("⬇️ Download", data=content,
                                   file_name=f"career_{datetime.now().strftime('%Y%m%d_%H%M')}.{ext}",
                                   mime="text/plain", use_container_width=True)

        with st.expander("⚠️ Data & Privacy"):
            if st.button("🗑️ Delete My Memory", use_container_width=True):
                ok, msg = delete_user_memory(user["id"])
                st.success(msg) if ok else st.error(msg)


# ─────────────────────────────────────────────────────────────────────────────
# Message renderer
# ─────────────────────────────────────────────────────────────────────────────
def render_message(msg: dict):
    lang    = st.session_state.language
    role    = msg["role"]
    content = msg["content"]
    ts      = msg.get("timestamp","")
    model   = msg.get("model","")
    personalized = msg.get("personalized", False)

    if role == "user":
        st.markdown(f"""
        <div class="chat-message user-message">
            <div class="message-header user-header">👤 {t('you', lang)}</div>
            <div class="message-content">{content}</div>
            <div class="message-timestamp">{ts}</div>
        </div>""", unsafe_allow_html=True)
    else:
        badges = ""
        if model:
            badges += f'<span class="model-badge">🤖 {model}</span> '
        if personalized:
            badges += '<span class="memory-badge">🧠 Personalized</span>'

        st.markdown(f"""
        <div class="chat-message assistant-message">
            <div class="message-header bot-header">Tech Career Consultant Bot</div>
            {badges}
            <div class="message-content">{content.replace(chr(10),'<br>')}</div>
            <div class="message-timestamp">{ts}</div>
        </div>""", unsafe_allow_html=True)

        sources = msg.get("sources",[])
        if sources and st.session_state.show_sources:
            chips = "".join(f'<span class="source-chip">[{s["index"]}] {s["source"]}</span>' for s in sources)
            with st.expander(f"{t('sources', lang)} ({len(sources)} chunks)"):
                st.markdown(chips, unsafe_allow_html=True)
                for s in sources:
                    st.markdown(
                        f'<div style="color:#1A2335;font-weight:700;margin-bottom:0.2rem">'
                        f'[{s["index"]}] {s["source"]}</div>'
                        f'<div style="color:#1A2335;font-size:0.82rem;margin-bottom:0.6rem">'
                        f'{s["preview"]}</div>'
                        f'<hr style="border-color:rgba(26,35,53,0.15)"/>',
                        unsafe_allow_html=True)

        queries = msg.get("queries_used",[])
        if queries and st.session_state.show_rag and len(queries) > 1:
            with st.expander(f"🔍 RAG Queries ({len(queries)})"):
                for i, q in enumerate(queries):
                    c = "#475569" if i == 0 else "#64748b"
                    lbl = "Original" if i == 0 else f"Variant {i}"
                    st.markdown(f'<span style="color:{c};font-size:0.8rem"><b>{lbl}:</b> {q}</span>', unsafe_allow_html=True)

        tcs = msg.get("tool_calls",[])
        if tcs and st.session_state.show_tools:
            icons = {"calculate_salary_range":"💰","analyze_skill_gap":"📊",
                     "map_career_path":"🗺️","score_resume_ats":"📄","generate_learning_plan":"📚"}
            with st.expander(f"{t('tools_used', lang)} ({len(tcs)})"):
                for tc in tcs:
                    icon = icons.get(tc["tool"],"🔧")
                    st.markdown(f'<div class="tool-card"><b style="color:#10b981">{icon} {tc["tool"]}()</b></div>', unsafe_allow_html=True)
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown('<div style="color:#1A2335;font-weight:700">Input:</div>', unsafe_allow_html=True)
                        st.json(tc["input"] if isinstance(tc["input"], dict) else {})
                    with c2:
                        st.markdown('<div style="color:#1A2335;font-weight:700">Output:</div>', unsafe_allow_html=True)
                        try: st.json(json.loads(tc["output"]))
                        except: st.code(tc["output"][:300])

        if st.session_state.show_costs and msg.get("cost_info"):
            ci = msg["cost_info"]
            with st.expander("💸 Token & Cost"):
                c1,c2,c3 = st.columns(3)
                c1.metric("Input Tokens",  f'{ci.get("input_tokens",0):,}')
                c2.metric("Output Tokens", f'{ci.get("output_tokens",0):,}')
                c3.metric("Cost",          f'${ci.get("total_cost_usd",0):.5f}')
                st.caption(f"Provider: {ci.get('provider','openai')} · Model: {ci.get('model','')}")


# ─────────────────────────────────────────────────────────────────────────────
# Process message
# ─────────────────────────────────────────────────────────────────────────────
def process_message(user_input: str):
    is_valid, error = validate_user_input(user_input)
    if not is_valid:
        st.error(f"⚠️ {error}")
        return

    clean   = sanitize_input(user_input)
    ts      = datetime.now().strftime("%H:%M")
    lang    = st.session_state.language
    profile = st.session_state.user_profile

    st.session_state.messages.append({"role":"user","content":clean,"timestamp":ts})

    with st.spinner(f" {t('input_placeholder', lang)[:30]}..."):
        try:
            result = st.session_state.bot.chat(clean)
            personalized = bool(profile.get("current_role") or profile.get("target_role"))
            model_label  = f"{PROVIDERS[st.session_state.selected_provider]['display_name']} / {st.session_state.selected_model}"

            st.session_state.messages.append({
                "role":         "assistant",
                "content":      result["response"],
                "timestamp":    datetime.now().strftime("%H:%M"),
                "sources":      result.get("sources",[]),
                "queries_used": result.get("queries_used",[]),
                "tool_calls":   result.get("tool_calls",[]),
                "cost_info":    result.get("cost_info",{}),
                "personalized": personalized,
                "model":        model_label,
            })
            # Auto-save full session to ChromaDB after every exchange
            if st.session_state.current_user:
                _title = auto_title_session(st.session_state.messages)
                save_session(
                    st.session_state.current_user["id"],
                    _title,
                    st.session_state.messages
                )
                update_user_stats(
                    st.session_state.current_user["id"],
                    queries=1,
                    tool_calls=len(result.get("tool_calls", [])),
                    cost_usd=result.get("cost_info", {}).get("total_cost_usd", 0.0)
                )
        except Exception as e:
            st.session_state.messages.append({
                "role":"assistant","content":f"⚠️ Error: {str(e)[:200]}",
                "timestamp":datetime.now().strftime("%H:%M"),
                "sources":[],"queries_used":[],"tool_calls":[],"cost_info":{}
            })


# ─────────────────────────────────────────────────────────────────────────────
# Welcome screen
# ─────────────────────────────────────────────────────────────────────────────
def render_welcome():
    lang    = st.session_state.language
    profile = st.session_state.user_profile
    user    = st.session_state.current_user
    name    = profile.get("full_name") or user["username"]
    cur     = profile.get("current_role","")
    tgt     = profile.get("target_role","")

    subtitle = (f"Ready to help you move from <b>{cur}</b> → <b>{tgt}</b>"
                if cur and tgt else
                t("complete_profile", lang))

    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(66,153,225,0.08),rgba(99,179,237,0.04));
        border:1px solid rgba(99,179,237,0.15);border-radius:16px;padding:2rem;
        text-align:center;margin:1.5rem auto;max-width:580px;">
        <div style="font-size:2.5rem;margin-bottom:0.8rem"></div>
        <div style="font-family:'DM Serif Display',serif;color:#000000;font-size:1.3rem">
            {t('welcome_back', lang)}, {name}! 👋</div>
        <div style="color:#000000;font-size:0.88rem;line-height:1.6;margin-top:0.4rem">{subtitle}</div>
    </div>""", unsafe_allow_html=True)

    # Profile-aware prompts
    prompts = []
    if cur and tgt:
        prompts.append(f"🗺️ Map my career path from {cur} to {tgt}")
    if profile.get("skills"):
        s3 = ", ".join((profile.get("skills") or "").split(",")[:3])
        prompts.append(f"📊 Analyze my skill gap given I know {s3}")
    if profile.get("location") and tgt:
        prompts.append(f"💰 What is the salary for {tgt} in {profile['location']}?")
    generic = ["🔍 Fastest growing jobs 2024?","📄 How to make my resume ATS-friendly?",
               "💰 Data Scientist salary in Germany?","🌍 Best cities for remote tech workers?"]
    while len(prompts) < 6:
        prompts.append(generic[len(prompts) % len(generic)])

    st.markdown(f'<div style="font-size:0.74rem;color:#000000;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;margin:1rem 0 0.5rem">{t("quick_prompts", lang)}</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, p in enumerate(prompts[:6]):
        with cols[i % 2]:
            if st.button(p, use_container_width=True, key=f"qp_{i}"):
                if not st.session_state.bot_initialized:
                    st.warning("Connect a model in the sidebar first.")
                else:
                    process_message(p)
                    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    init_session()
    lang = st.session_state.get("language","en")
    inject_styles(rtl=is_rtl(lang))

    if not st.session_state.current_user:
        render_auth_page()
        return

    # ── Auto-connect on login if key is in .env and bot not yet started ──────
    if (not st.session_state.bot_initialized
            and config.OPENAI_API_KEY
            and not st.session_state.get("auto_connect_attempted")):
        st.session_state.auto_connect_attempted = True
        st.session_state.api_keys["openai"] = config.OPENAI_API_KEY
        with st.spinner(" Loading your bot........."):
             initialize_bot()

    render_sidebar()

    user    = st.session_state.current_user
    profile = st.session_state.user_profile
    name    = profile.get("full_name") or user["username"]
    tgt     = profile.get("target_role","Career Explorer")
    provider_label = PROVIDERS[st.session_state.selected_provider]["icon"] + " " + PROVIDERS[st.session_state.selected_provider]["display_name"]
    model_label    = st.session_state.selected_model
    lang_flag      = LANGUAGES.get(lang,{}).get("flag","🌍")

    ok_color = "#10b981" if st.session_state.bot_initialized else "#ef4444"
    ok_text  = t("online" if st.session_state.bot_initialized else "offline", lang)

    st.markdown(f"""
    <div class="app-header">
        <h1 class="app-title"> Tech Career Consultant Bot</h1>
        <p class="app-subtitle">
            {lang_flag} {LANGUAGES.get(lang,{}).get('native','English')} &nbsp;·&nbsp;
            {provider_label} / {model_label} &nbsp;·&nbsp;
            Personalized for {name} · Target: {tgt}
        </p>
        <span style="font-size:0.78rem;color:{ok_color};font-weight:600">{ok_text}</span>
    </div>""", unsafe_allow_html=True)


    # Chat
    if not st.session_state.messages:
        render_welcome()
    else:
        for msg in st.session_state.messages:
            render_message(msg)
        # Process pending user message
        if (st.session_state.messages and
                st.session_state.messages[-1]["role"] == "user" and
                st.session_state.bot_initialized):
            process_message(st.session_state.messages[-1]["content"])
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()

    if not st.session_state.bot_initialized:
        st.info(f"👈 Select a model provider, enter your API key, and click {t('connect', lang)}.")
    else:
        c1, c2 = st.columns([6, 1])
        with c1:
            user_input = st.text_area("Message", height=70, key="user_input",
                                       placeholder=t("input_placeholder", lang),
                                       label_visibility="collapsed")
        with c2:
            st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
            if st.button(t("Send", lang), use_container_width=True):
                if user_input and user_input.strip():
                    process_message(user_input.strip())
                    st.rerun()

        # ── 5 knowledge-base grounded quick prompts ─────────────────────────
        KB_PROMPTS = [
            ("📈", "Top 10 fastest growing jobs 2024–2028?",
             "According to the WEF Future of Jobs Report 2024, what are the top 10 fastest "
             "growing job roles from 2024 to 2028 with their expected growth percentages and required skills?"),
            ("💰", "Software Engineer salary: USA vs UK vs Germany?",
             "Based on the salary intelligence database, compare Software Engineer salaries at "
             "junior, mid, senior, and staff levels across USA, UK, and Germany."),
            ("☁️", "Which Microsoft or AWS cloud certification should I get first?",
             "Based on the Microsoft Cloud Certification Guide and AWS Course Catalog, which "
             "cloud certification is best for beginners, what does it cost, how long to prepare, "
             "and what salary premium can I expect after getting certified?"),
            ("📄", "How do I write a resume that passes ATS screening?",
             "Based on the resume and cover letter guide, what are the essential sections of a "
             "strong resume, how should it be formatted to pass ATS systems, and what are the "
             "most common mistakes that get resumes rejected?"),
            ("⭐", "How do I answer behavioural interview questions using STAR?",
             "Explain the STAR method for answering behavioural interview questions and give "
             "3 complete example answers for: tell me about a time you showed leadership, "
             "describe a challenge you overcame, and give an example of working under pressure."),
        ]

        st.markdown(
            f'<div style="font-size:0.72rem;color:#000000;font-weight:600;'
            f'margin:0.5rem 0 0.4rem;text-transform:uppercase;letter-spacing:0.08em">'
            f'💡 {t("quick_prompts", lang)} — from the knowledge base</div>',
            unsafe_allow_html=True
        )
        qcols = st.columns(5)
        for i, (icon, label, full_q) in enumerate(KB_PROMPTS):
            with qcols[i]:
                if st.button(f"{icon} {label}", use_container_width=True,
                             key=f"kbq_{i}", help=full_q[:120]):
                    process_message(full_q)
                    st.rerun()


if __name__ == "__main__":
    main()