"""
Multi-Language Manager - Consultant Bot
Handles UI translations and language-aware prompt building.
Supports: English, French, Spanish, German, Arabic, Chinese, Portuguese, Swahili
"""

# ── Supported languages ───────────────────────────────────────────────────────
LANGUAGES = {
    "en": {"name": "English",    "native": "English",    "flag": "🇬🇧", "rtl": False},
    "fr": {"name": "French",     "native": "Français",   "flag": "🇫🇷", "rtl": False},
    "es": {"name": "Spanish",    "native": "Español",    "flag": "🇪🇸", "rtl": False},
    "de": {"name": "German",     "native": "Deutsch",    "flag": "🇩🇪", "rtl": False},
    "ar": {"name": "Arabic",     "native": "العربية",    "flag": "🇸🇦", "rtl": True},
    "zh": {"name": "Chinese",    "native": "中文",        "flag": "🇨🇳", "rtl": False},
    "pt": {"name": "Portuguese", "native": "Português",  "flag": "🇧🇷", "rtl": False},
    "sw": {"name": "Swahili",    "native": "Kiswahili",  "flag": "🇰🇪", "rtl": False},
}

# ── UI string translations ────────────────────────────────────────────────────
UI_STRINGS = {
    # Sidebar & auth
    "app_subtitle":       {"en":"Advanced Career Consultant · Powered by GPT-4o + RAG",
                           "fr":"Consultant Carrière Avancé · Propulsé par GPT-4o + RAG",
                           "es":"Consultor de Carrera Avanzado · Impulsado por GPT-4o + RAG",
                           "de":"Erweiterter Karriereberater · Betrieben von GPT-4o + RAG",
                           "ar":"مستشار مهني متقدم · مدعوم بـ GPT-4o + RAG",
                           "zh":"高级职业顾问 · 由 GPT-4o + RAG 驱动",
                           "pt":"Consultor de Carreira Avançado · Powered by GPT-4o + RAG",
                           "sw":"Mshauri wa Kazi wa Hali ya Juu · Inayoendeshwa na GPT-4o + RAG"},
    "login":              {"en":"Login",   "fr":"Connexion","es":"Iniciar sesión",
                           "de":"Anmelden","ar":"تسجيل الدخول","zh":"登录","pt":"Entrar","sw":"Ingia"},
    "register":           {"en":"Create Account","fr":"Créer un compte","es":"Crear cuenta",
                           "de":"Konto erstellen","ar":"إنشاء حساب","zh":"创建账户",
                           "pt":"Criar conta","sw":"Unda Akaunti"},
    "username":           {"en":"Username","fr":"Nom d'utilisateur","es":"Usuario",
                           "de":"Benutzername","ar":"اسم المستخدم","zh":"用户名",
                           "pt":"Nome de usuário","sw":"Jina la mtumiaji"},
    "password":           {"en":"Password","fr":"Mot de passe","es":"Contraseña",
                           "de":"Passwort","ar":"كلمة المرور","zh":"密码",
                           "pt":"Senha","sw":"Nywila"},
    "email":              {"en":"Email","fr":"E-mail","es":"Correo electrónico",
                           "de":"E-Mail","ar":"البريد الإلكتروني","zh":"邮箱",
                           "pt":"E-mail","sw":"Barua pepe"},
    "connect":            {"en":"🚀 Connect","fr":"🚀 Connecter","es":"🚀 Conectar",
                           "de":"🚀 Verbinden","ar":"🚀 اتصال","zh":"🚀 连接",
                           "pt":"🚀 Conectar","sw":"🚀 Unganisha"},
    "clear_chat":         {"en":"🔄 Clear Chat","fr":"🔄 Effacer","es":"🔄 Borrar chat",
                           "de":"🔄 Chat leeren","ar":"🔄 مسح المحادثة","zh":"🔄 清除对话",
                           "pt":"🔄 Limpar","sw":"🔄 Futa"},
    "logout":             {"en":"🚪 Logout","fr":"🚪 Déconnexion","es":"🚪 Cerrar sesión",
                           "de":"🚪 Abmelden","ar":"🚪 تسجيل الخروج","zh":"🚪 退出",
                           "pt":"🚪 Sair","sw":"🚪 Toka"},
    "save_profile":       {"en":"💾 Save Profile","fr":"💾 Sauvegarder","es":"💾 Guardar perfil",
                           "de":"💾 Profil speichern","ar":"💾 حفظ الملف","zh":"💾 保存资料",
                           "pt":"💾 Salvar","sw":"💾 Hifadhi"},
    "my_profile":         {"en":"👤 My Profile","fr":"👤 Mon Profil","es":"👤 Mi Perfil",
                           "de":"👤 Mein Profil","ar":"👤 ملفي","zh":"👤 我的资料",
                           "pt":"👤 Meu Perfil","sw":"👤 Wasifu Wangu"},
    "send":               {"en":"Send 🧭","fr":"Envoyer 🧭","es":"Enviar 🧭",
                           "de":"Senden 🧭","ar":"إرسال 🧭","zh":"发送 🧭",
                           "pt":"Enviar 🧭","sw":"Tuma 🧭"},
    "input_placeholder":  {"en":"Ask anything about your career — salary, skills, transitions, resume...",
                           "fr":"Posez n'importe quelle question sur votre carrière...",
                           "es":"Pregunta lo que quieras sobre tu carrera...",
                           "de":"Stellen Sie eine Frage zu Ihrer Karriere...",
                           "ar":"اسأل عن أي شيء يتعلق بمسيرتك المهنية...",
                           "zh":"询问有关您职业的任何问题——薪资、技能、转型...",
                           "pt":"Pergunte qualquer coisa sobre sua carreira...",
                           "sw":"Uliza chochote kuhusu kazi yako..."},
    "sources":            {"en":"📚 Sources","fr":"📚 Sources","es":"📚 Fuentes",
                           "de":"📚 Quellen","ar":"📚 المصادر","zh":"📚 来源",
                           "pt":"📚 Fontes","sw":"📚 Vyanzo"},
    "tools_used":         {"en":"🔧 Tool Calls","fr":"🔧 Outils","es":"🔧 Herramientas",
                           "de":"🔧 Werkzeuge","ar":"🔧 الأدوات","zh":"🔧 工具调用",
                           "pt":"🔧 Ferramentas","sw":"🔧 Zana"},
    "model_settings":     {"en":"🤖 Model Settings","fr":"🤖 Paramètres du modèle",
                           "es":"🤖 Configuración del modelo","de":"🤖 Modelleinstellungen",
                           "ar":"🤖 إعدادات النموذج","zh":"🤖 模型设置",
                           "pt":"🤖 Configurações do modelo","sw":"🤖 Mipangilio ya Modeli"},
    "language":           {"en":"🌍 Language","fr":"🌍 Langue","es":"🌍 Idioma",
                           "de":"🌍 Sprache","ar":"🌍 اللغة","zh":"🌍 语言",
                           "pt":"🌍 Idioma","sw":"🌍 Lugha"},
    "quick_prompts":      {"en":"Quick prompts","fr":"Questions rapides","es":"Preguntas rápidas",
                           "de":"Schnellfragen","ar":"أسئلة سريعة","zh":"快速提问",
                           "pt":"Perguntas rápidas","sw":"Maswali ya haraka"},
    "welcome_back":       {"en":"Welcome back","fr":"Bon retour","es":"Bienvenido de nuevo",
                           "de":"Willkommen zurück","ar":"مرحباً بعودتك","zh":"欢迎回来",
                           "pt":"Bem-vindo de volta","sw":"Karibu tena"},
    "current_role":       {"en":"Current Role","fr":"Poste actuel","es":"Puesto actual",
                           "de":"Aktuelle Position","ar":"الدور الحالي","zh":"当前职位",
                           "pt":"Cargo atual","sw":"Nafasi ya Sasa"},
    "target_role":        {"en":"Target Role","fr":"Poste cible","es":"Puesto objetivo",
                           "de":"Zielposition","ar":"الدور المستهدف","zh":"目标职位",
                           "pt":"Cargo desejado","sw":"Nafasi Lengwa"},
    "years_exp":          {"en":"Years Experience","fr":"Années d'expérience","es":"Años de experiencia",
                           "de":"Jahre Erfahrung","ar":"سنوات الخبرة","zh":"工作年限",
                           "pt":"Anos de experiência","sw":"Miaka ya Uzoefu"},
    "location":           {"en":"Location","fr":"Localisation","es":"Ubicación",
                           "de":"Standort","ar":"الموقع","zh":"地点",
                           "pt":"Localização","sw":"Mahali"},
    "skills":             {"en":"Current Skills","fr":"Compétences actuelles","es":"Habilidades actuales",
                           "de":"Aktuelle Fähigkeiten","ar":"المهارات الحالية","zh":"当前技能",
                           "pt":"Habilidades atuais","sw":"Ujuzi wa Sasa"},
    "goals":              {"en":"Career Goals","fr":"Objectifs de carrière","es":"Objetivos de carrera",
                           "de":"Karriereziele","ar":"أهداف المسيرة المهنية","zh":"职业目标",
                           "pt":"Objetivos de carreira","sw":"Malengo ya Kazi"},
    "session_stats":      {"en":"📊 Session Stats","fr":"📊 Statistiques","es":"📊 Estadísticas",
                           "de":"📊 Sitzungsstatistik","ar":"📊 إحصائيات الجلسة","zh":"📊 会话统计",
                           "pt":"📊 Estatísticas","sw":"📊 Takwimu za Kipindi"},
    "export":             {"en":"💾 Export","fr":"💾 Exporter","es":"💾 Exportar",
                           "de":"💾 Exportieren","ar":"💾 تصدير","zh":"💾 导出",
                           "pt":"💾 Exportar","sw":"💾 Hamisha"},
    "online":             {"en":"● Online — RAG + Memory Active","fr":"● En ligne — RAG + Mémoire actifs",
                           "es":"● En línea — RAG + Memoria activos","de":"● Online — RAG + Speicher aktiv",
                           "ar":"● متصل — RAG + الذاكرة نشطة","zh":"● 在线 — RAG + 记忆已启用",
                           "pt":"● Online — RAG + Memória ativos","sw":"● Mtandaoni — RAG + Kumbukumbu Hai"},
    "offline":            {"en":"● Offline — Enter API Key","fr":"● Hors ligne — Entrez la clé API",
                           "es":"● Desconectado — Ingrese la clave API","de":"● Offline — API-Schlüssel eingeben",
                           "ar":"● غير متصل — أدخل مفتاح API","zh":"● 离线 — 请输入 API 密钥",
                           "pt":"● Offline — Insira a chave API","sw":"● Nje ya mtandao — Ingiza Ufunguo wa API"},
    "you":                {"en":"YOU","fr":"VOUS","es":"TÚ","de":"SIE",
                           "ar":"أنت","zh":"您","pt":"VOCÊ","sw":"WEWE"},
                           "fine_tuning":        {"en":"🧪 Fine-Tuning","fr":"🧪 Réglage fin","es":"🧪 Ajuste fino",
                           "de":"🧪 Feinabstimmung","ar":"🧪 الضبط الدقيق","zh":"🧪 微调",
                           "pt":"🧪 Ajuste fino","sw":"🧪 Urekebishaji"},
    "rag_strategy":       {"en":"🔬 RAG Strategy","fr":"🔬 Stratégie RAG","es":"🔬 Estrategia RAG",
                           "de":"🔬 RAG-Strategie","ar":"🔬 استراتيجية RAG","zh":"🔬 RAG策略",
                           "pt":"🔬 Estratégia RAG","sw":"🔬 Mkakati wa RAG"},
    "knowledge_base":     {"en":"📚 Knowledge Base","fr":"📚 Base de connaissances","es":"📚 Base de conocimiento",
                           "de":"📚 Wissensbasis","ar":"📚 قاعدة المعرفة","zh":"📚 知识库",
                           "pt":"📚 Base de conhecimento","sw":"📚 Msingi wa Maarifa"},
    "display":            {"en":"⚙️ Display","fr":"⚙️ Affichage","es":"⚙️ Pantalla",
                           "de":"⚙️ Anzeige","ar":"⚙️ العرض","zh":"⚙️ 显示",
                           "pt":"⚙️ Exibição","sw":"⚙️ Onyesho"},
    "conv_history":       {"en":"💬 Conversation History","fr":"💬 Historique","es":"💬 Historial",
                           "de":"💬 Gesprächsverlauf","ar":"💬 سجل المحادثات","zh":"💬 对话历史",
                           "pt":"💬 Histórico","sw":"💬 Historia ya Mazungumzo"},
    "new_conversation":   {"en":"✏️ New Conversation","fr":"✏️ Nouvelle conversation","es":"✏️ Nueva conversación",
                           "de":"✏️ Neues Gespräch","ar":"✏️ محادثة جديدة","zh":"✏️ 新对话",
                           "pt":"✏️ Nova conversa","sw":"✏️ Mazungumzo Mapya"},
    "recent":             {"en":"Recent","fr":"Récent","es":"Reciente",
                           "de":"Kürzlich","ar":"الأخيرة","zh":"最近",
                           "pt":"Recente","sw":"Hivi Karibuni"},
    "complete_profile":   {"en":"Complete your profile in the sidebar for personalized advice.",
                           "fr":"Complétez votre profil dans la barre latérale.",
                           "es":"Completa tu perfil en la barra lateral.",
                           "de":"Vervollständigen Sie Ihr Profil in der Seitenleiste.",
                           "ar":"أكمل ملفك الشخصي في الشريط الجانبي.",
                           "zh":"请在侧边栏完善您的个人资料。",
                           "pt":"Complete seu perfil na barra lateral.",
                           "sw":"Kamilisha wasifu wako kwenye upau wa pembeni."},
                           
}


def t(key: str, lang: str = "en") -> str:
    """Translate a UI string key to the given language, falling back to English."""
    strings = UI_STRINGS.get(key, {})
    return strings.get(lang) or strings.get("en") or key


def get_language_options() -> list[tuple[str, str]]:
    """Return list of (code, display_label) tuples for the selectbox."""
    return [(code, f"{info['flag']} {info['native']}") for code, info in LANGUAGES.items()]


def get_response_language_instruction(lang: str) -> str:
    """
    Return an instruction to append to the system prompt so the LLM
    responds in the correct language.
    """
    if lang == "en":
        return ""  # Default, no instruction needed

    lang_name = LANGUAGES.get(lang, {}).get("name", "English")
    native    = LANGUAGES.get(lang, {}).get("native", "")

    instructions = {
        "fr": f"IMPORTANT: You MUST respond entirely in French (Français). All career advice, salary figures, explanations, and next steps must be in French.",
        "es": f"IMPORTANTE: Debes responder completamente en español. Todos los consejos de carrera, cifras salariales, explicaciones y próximos pasos deben estar en español.",
        "de": f"WICHTIG: Sie MÜSSEN vollständig auf Deutsch antworten. Alle Karriereberatungen, Gehaltsangaben, Erklärungen und nächsten Schritte müssen auf Deutsch sein.",
        "ar": f"مهم جداً: يجب أن تجيب بالكامل باللغة العربية. يجب أن تكون جميع نصائح المسيرة المهنية والأرقام والتفسيرات والخطوات التالية باللغة العربية.",
        "zh": f"重要提示：您必须完全用中文回答。所有职业建议、薪资数据、解释和下一步行动都必须用中文。",
        "pt": f"IMPORTANTE: Você DEVE responder completamente em português. Todos os conselhos de carreira, salários, explicações e próximos passos devem estar em português.",
        "sw": f"MUHIMU: Lazima ujibu kwa Kiswahili kamili. Ushauri wote wa kazi, takwimu za mshahara, maelezo na hatua za mwisho lazima ziwe kwa Kiswahili.",
    }
    return instructions.get(lang, f"IMPORTANT: Respond entirely in {lang_name} ({native}).")


def is_rtl(lang: str) -> bool:
    """Return True if the language is right-to-left (e.g. Arabic)."""
    return LANGUAGES.get(lang, {}).get("rtl", False)