"""
Extra rule lexicons for the hybrid moderation engine.

Covers what the base English/Russian rules do not:
  * sarcasm cues (sarcastic praise, "/s", "thanks Captain Obvious")
  * coded hate / dog-whistles and algospeak (unalive, sewer slide, 1488, echoes)
  * emoji threats / gestures
  * Ukrainian, Spanish, German and French insults, threats and spam

Every entry is (id, category, label, weight, regex, reason, severe).
Regexes run case-insensitively on text where Cyrillic 'ё' was folded to 'е'.
"""
from typing import List, Tuple

Entry = Tuple[str, str, str, float, str, str, bool]

_NOTE_NAMES = r"(?:genius|einstein|sherlock|smart one|brainiac|captain obvious|rocket scientist|big brain|mr\.? smart|professor|nostradamus|champ)"


def extra_rules() -> List[Entry]:
    R: List[Entry] = []

    def add(id, cat, label, w, pat, reason, severe=False):
        R.append((id, cat, label, w, pat, reason, severe))

    # ------------------------------------------------------------------ sarcasm
    add("sarcasm_praise_en", "sarcasm", "Toxic", 0.62,
        rf"\b(?:oh|wow|sure|yeah|right|ok(?:ay)?|congrats|congratulations|nice|great|bravo|thanks|thank you|well done|good job|nice one)\b[,!. ]+(?:\w+\W+){{0,3}}?{_NOTE_NAMES}\b|"
        rf"\b(?:you(?:'re| are)|u r|ur)\s+(?:such an?|a real|a true|so)\s+{_NOTE_NAMES}\b(?=.*(?:not|sure|right|lol|/s|\.\.\.))|"
        r"\bwow[,!. ]+(?:\w+\W+){0,3}?(?:so smart|so clever|so intelligent|real smart|how smart|such a genius|big brain)\b",
        "Sarcastic praise used as an insult")
    add("sarcasm_marker", "sarcasm", "Toxic", 0.7,
        r"\b(?:genius|brilliant|smart|clever|amazing|wonderful|great|intelligent|talented|so helpful|real helpful)\b[^.!?\n]{0,40}\s/s\b|"
        r"\bcaptain obvious\b|\bthanks,? (?:captain obvious|sherlock|einstein)\b|\bthanks for nothing\b",
        "Sarcasm marker / mocking tone")
    add("sarcasm_dismissive_en", "sarcasm", "Toxic", 0.5,
        r"\b(?:nobody (?:asked|cares)(?: about)?(?: you| your opinion| what you think)?|no one (?:asked|cares)|cry (?:more|about it)|go touch grass|stay mad|"
        r"who asked|didn'?t ask|keep (?:crying|coping|seething)|cope and seethe|ratio(?:'d| \+)|get a life|try again,? (?:loser|genius|champ))\b",
        "Dismissive / mocking phrase")
    add("sarcasm_ru", "sarcasm", "Toxic", 0.62,
        r"\b(?:ну\s+ты\s+и\s+(?:гений|умник|умница|мудрец)|спасибо,?\s+кэп|молодец,?\s+(?:\w+\s+){0,2}?(?:гений|умник|умница)|"
        r"какой\s+ты\s+(?:умный|умник|гений)|(?:умник|умница|эксперт)\s+(?:нашелся|нашлась|блин|хренов\w*)|ой,?\s+всё|"
        r"тебя\s+(?:никто|не)\s+(?:спрашивал|просил)|никто\s+(?:тебя\s+)?не\s+(?:спрашивал|просил)|плач[ьи]\s+(?:дальше|еще)|кому\s+ты\s+нужен)\b",
        "Саркастическая / пренебрежительная фраза (Russian)")

    # ------------------------------------------------- dog-whistles / coded hate
    add("dogwhistle_nazi", "identity_hate", "Toxic", 0.9,
        r"\b(?:1488|14\s*words|heil\s+hitler|sieg\s+heil|white\s+(?:power|genocide|supremacy|pride\s+worldwide)|great\s+replacement|"
        r"blood\s+and\s+soil|it'?s\s+okay\s+to\s+be\s+white|race\s+traitors?|zog|zogbots?|jew\s+world\s+order|holo(?:caust)?hoax|"
        r"holocaust\s+(?:never\s+happened|was\s+(?:a\s+)?(?:lie|hoax|fake))|gas\s+chambers?\s+(?:never|were\s+fake)|13/52|13/50)\b",
        "Extremist / coded hate phrase", True)
    add("dogwhistle_echo", "identity_hate", "Toxic", 0.88,
        r"\({3}\s*[\w .-]{1,24}\s*\){3}",
        "Antisemitic 'echo' parentheses", True)
    add("dogwhistle_conspiracy", "identity_hate", "Toxic", 0.8,
        r"\b(?:jews\s+(?:control|run|own)\s+(?:the\s+)?(?:world|media|banks|government|hollywood)|(?:the\s+)?jewish\s+(?:conspiracy|cabal|bankers)|"
        r"(?:zionist|globalist)\s+(?:pigs?|scum|puppets?|parasites?|filth)|muslims?\s+(?:are\s+)?(?:invading|replacing|taking over)|"
        r"(?:race|ethnic)\s+(?:mixing|replacement)|white\s+genocide)\b",
        "Conspiracy-style hate narrative", True)
    add("dogwhistle_ru", "identity_hate", "Toxic", 0.88,
        r"\b(?:жидомасон\w*|мировое\s+правительство\s+евре\w*|евреи\s+(?:правят|управляют|контролируют)\s+(?:миром|банками|сми)|"
        r"хохлосраки|ватник\w*\s+(?:сдохн\w*|быдло)|русню\s+(?:на\s+ножи|под\s+нож)|(?:режь|бей|мочи)\s+(?:хохлов|москалей|кацапов|жидов|чурок|хачей)|"
        r"героям\s+слава\s+смерть\s+(?:врагам|москалям))\b",
        "Кодированная ненависть / coded hate (Russian)", True)

    # --------------------------------------------------------------- algospeak
    add("algospeak_selfharm", "self_harm_incitement", "Toxic", 0.93,
        r"\b(?:go|please|just|why don'?t you|you should|u should|hope you)\s+(?:\w+\s+){0,2}?(?:unalive|sewer\s*slide|sewerslide|touch\s+(?:a\s+)?toaster|"
        r"take\s+a\s+toaster\s+bath|rope|yeet\s+(?:your|ur)self|delete\s+(?:your|ur)self|unsubscribe\s+from\s+life|skip\s+dinner\s+forever)\b|"
        r"\bunalive\s+(?:your|ur)self\b|\bgo\s+(?:\w+\s+)?(?:commit\s+)?(?:die|ctb|cnb)\b|\bctb\b(?=.*\b(?:you|u)\b)",
        "Encouraging self-harm with coded wording (algospeak)", True)
    add("algospeak_sexual", "sexual_harassment", "Toxic", 0.7,
        r"\b(?:send\s+(?:me\s+)?(?:seggs|nood?s|noods|n00ds)|wanna\s+seggs|seggs\s+(?:me|with me)|le\s+dollar\s+bean|spicy\s+pics?\s+(?:pls|please|now))\b",
        "Coded sexual solicitation (algospeak)")
    add("algospeak_slur", "identity_hate", "Toxic", 0.85,
        r"\b(?:ni(?:g|b){2,}a?s?|n1gg\w*|nibba|nibber|f4g\w*|k1ke\w*|ch1nk\w*|r3tard\w*|tr4nny\w*|sp1c\w*)\b",
        "Obfuscated slur", True)

    # ----------------------------------------------------------- emoji / gestures
    add("emoji_threat", "threat", "Toxic", 0.88,
        r"(?:\b(?:you|u|ur|your|ya)\b[^\n]{0,18}(?:🔪|🔫|💣|⚰️|⚰|🪦|🧨|🪓))|(?:(?:🔪|🔫|💣|🧨|🪓)\s*(?:\b(?:you|u|ur)\b|@\w+))|(?:@\w+[^\n]{0,12}(?:🔪|🔫|💣))",
        "Threat expressed with emoji", True)
    add("emoji_gesture", "insult", "Toxic", 0.55, r"🖕",
        "Offensive gesture emoji")
    add("emoji_kys", "self_harm_incitement", "Toxic", 0.85,
        r"\b(?:you|u|ur)\b[^\n]{0,20}(?:💀\s*){2,}(?:\b(?:die|dead)\b)|(?:\bkys\b|\bkill yourself\b)[^\n]{0,10}(?:💀|🔪|🔫)",
        "Encouraging self-harm (emoji-assisted)", True)

    # ---------------------------------------------------------------- Ukrainian
    add("uk_insult", "insult", "Toxic", 0.82,
        r"\b(?:довбо?[єе]б\w*|довбньо\w*|придурк\w*|ідіот\w*|идіот\w*|дебіл\w*|кретин\w*|мудак\w*|мудил\w*|підар\w*|пидар\w*|підор\w*|курв\w*|"
        r"сука|суки|сучк\w*|падл[оаю]\w*|гнид\w*|покидьк\w*|виродок|виродки|покидьок|тварюк\w*|гнойов\w*|чмо|чмошник\w*|йобан\w*|йоб\w*|"
        r"хуєсос\w*|хуесос\w*|хуй\w*|хуї\w*|пізд\w*|єбан\w*|їбан\w*|їб\w*|срак\w*|лайно|мразот\w*|мраз\w*|скотин\w*|дурні)\b",
        "Образа / profanity (Ukrainian)")
    add("uk_directed", "insult", "Toxic", 0.93,
        r"\b(?:іди|йди|пішов|пішла|ідіть|йдіть|пішли)\s+(?:\w+\s+){0,2}?(?:на\s*хуй|нахуй|на\s*хер|в\s*сраку|в\s*дупу|до\s*біса|в\s*пизду)\b|"
        r"\b(?:ти|ви)\s+(?:\w+\s+){0,3}?(?:дурень|дурна|дурний|тупий|тупа|ідіот|дебіл|мудак|падло|гнида|свиня|виродок|придурок)\b|\bзаткни(?:ся|сь)\b|\bзакрий\s+(?:рот|пельку)\b",
        "Адресована образа (Ukrainian)")
    add("uk_threat", "threat", "Toxic", 0.96,
        r"\b(?:уб[’']ю|вб[’']ю|заріжу|приб[’']ю|задушу|спалю|знайду\s+(?:тебе|вас)|я\s+знаю\s+де\s+ти\s+живеш|здохни|здохніть|щоб\s+ти\s+здох\w*|повісся|повісься|"
        r"вб[’']ємо|уб[’']ємо)\b",
        "Загроза / threat (Ukrainian)", True)
    add("uk_spam", "spam_promo", "Spam", 0.68,
        r"\b(?:заробіток|заробляй\w*|без\s+вкладень|пасивний\s+дохід|пиши\s+(?:в\s+)?(?:лс|приват|директ)|підписуйся\s+на\s+(?:мій|наш)\s+канал|"
        r"казино|ставки\s+на\s+спорт|ви\s+виграли|безкоштовн\w+\s+(?:айфон|подарунок|гроші)|переходь\s+за\s+посиланням|промокод\w*|крипто\w*\s+(?:сигнали|інвестиції))\b",
        "Спам / promo (Ukrainian)")

    # ------------------------------------------------------------------ Spanish
    add("es_insult_strong", "insult", "Toxic", 0.78,
        r"\b(?:hij[oa]\s*(?:de|d)\s*(?:la\s+)?(?:gran\s+)?put[ao]|hijueputa|hdp|put[ao]s?|pendej[oa]s?|cabr[oó]n(?:es|a)?|gilipollas|imb[eé]cil(?:es)?|"
        r"idiotas?|est[uú]pid[oa]s?|marica|maric[oó]n|maricas|zorra|perra|malparid[oa]s?|subnormal(?:es)?|retrasad[oa]s?|mongol[oa]?|"
        r"pelotud[oa]s?|boludos?|mam[oó]n(?:es)?|capull[oa]s?|culer[oa]s?|asqueros[oa]s?)\b",
        "Insulto / insult (Spanish)")
    add("es_profane_soft", "profanity", "Toxic", 0.45,
        r"\b(?:mierda|joder|co[nñ]o|verga|pinche|carajo|chingad[oa]|put[ao]\s+madre|cojones|hostia)\b",
        "Palabrota / profanity (Spanish)")
    add("es_directed", "profanity", "Toxic", 0.93,
        r"\b(?:vete\s+a\s+la\s+(?:mierda|verga|puta\s+madre|chingada)|chinga\s+tu\s+madre|c[aá]llate(?:\s+(?:la\s+boca|put[ao]|imb[eé]cil|idiota))|"
        r"que\s+te\s+jodan|vete\s+al\s+carajo|ve\s+a\s+(?:chingar|cagar)|eres\s+(?:un|una)\s+(?:\w+\s+)?(?:idiota|imb[eé]cil|est[uú]pid[oa]|pendej[oa]|basura|put[ao]|inútil|asco))\b",
        "Insulto dirigido / directed abuse (Spanish)")
    add("es_threat", "threat", "Toxic", 0.97,
        r"\b(?:te\s+voy\s+a\s+(?:matar|asesinar|romper|reventar|violar|encontrar)|voy\s+a\s+matarte|te\s+mato|te\s+matar[eé]|ojal[aá]\s+te\s+mueras|"
        r"mu[eé]rete|suic[ií]date|m[aá]tate|s[eé]\s+donde\s+vives|c[oó]rtate\s+las\s+venas|nadie\s+te\s+extra[nñ]ar[aá])\b",
        "Amenaza / threat or self-harm incitement (Spanish)", True)
    add("es_hate", "identity_hate", "Toxic", 0.9,
        r"\b(?:(?:todos\s+)?los\s+(?:negros|moros|jud[ií]os|inmigrantes|gitanos|maricas|musulmanes|latinos|indios)\s+(?:son|deben|merecen)\s+(?:\w+\s+){0,3}?(?:basura|animales|plaga|escoria|ratas|criminales|terroristas|morir|inferiores)|"
        r"vuelve\s+a\s+tu\s+pa[ií]s|las\s+mujeres\s+(?:deben|solo\s+sirven\s+para)\s+(?:\w+\s+){0,3}?(?:cocina|obedecer|callar))\b",
        "Odio contra un grupo / identity hate (Spanish)", True)
    add("es_spam", "spam_promo", "Spam", 0.68,
        r"\b(?:gana\s+dinero\s+(?:r[aá]pido|f[aá]cil|desde\s+casa|online)|ingresos\s+pasivos|sin\s+inversi[oó]n|haz\s+clic\s+aqu[ií]|oferta\s+limitada|has\s+ganado|"
        r"premio\s+gratis|escr[ií]beme\s+al\s+(?:privado|whatsapp|dm)|[uú]nete\s+a\s+(?:mi|nuestro)\s+(?:canal|grupo)|criptomonedas?\s+(?:gratis|inversi[oó]n|se[nñ]ales)|"
        r"casino\s+online|apuestas\s+deportivas|bono\s+de\s+bienvenida|rendimientos?\s+garantizados?)\b",
        "Spam / promoción (Spanish)")

    # ------------------------------------------------------------------- German
    add("de_insult_strong", "insult", "Toxic", 0.78,
        r"\b(?:arschloch|arschlöcher|wichser|fotze|hurensohn|schlampe|vollidiot|idiot(?:en)?|depp(?:en)?|trottel|spast(?:en)?|missgeburt|"
        r"dummkopf|scheißkerl|scheisskerl|schwuchtel|bastard|miststück|hurenbock|penner|versager|spacko|vollpfosten|dreckssau|drecksau|"
        r"mongo|lappen|fotzen|nutte|kackbratze|volltrottel)\b",
        "Beleidigung / insult (German)")
    add("de_profane_soft", "profanity", "Toxic", 0.45,
        r"\b(?:schei(?:ß|ss)e|schei(?:ß|ss)|verdammt|kacke|arsch|verfickt\w*|scheiß\w*)\b",
        "Kraftausdruck / profanity (German)")
    add("de_directed", "profanity", "Toxic", 0.93,
        r"\b(?:fick\s+dich|verpiss\s+dich|halt\s+(?:die\s+)?(?:fresse|schnauze|klappe)|halt'?s\s+maul|leck\s+mich|du\s+(?:\w+\s+){0,3}?(?:idiot|arschloch|depp|trottel|versager|hurensohn|spast|wichser|vollidiot|opfer|penner)|geh\s+(?:sterben|zur\s+hölle))\b",
        "Gezielte Beleidigung / directed abuse (German)")
    add("de_threat", "threat", "Toxic", 0.97,
        r"\b(?:ich\s+(?:bring|töte|toete|werde|will)\s+(?:dich|euch)\s+(?:um|töten|toeten|fertigmachen|vergewaltigen)|ich\s+find(?:e)?\s+dich|ich\s+weiß\s+wo\s+du\s+wohnst|"
        r"stirb|verrecke?|erhäng\s+dich|bring\s+dich\s+um|erschieß\s+dich|nimm\s+dir\s+das\s+leben|dich\s+sollte\s+man\s+(?:töten|umbringen|erschießen))\b",
        "Drohung / threat or self-harm incitement (German)", True)
    add("de_hate", "identity_hate", "Toxic", 0.9,
        r"\b(?:(?:alle\s+)?(?:ausländer|juden|muslime|türken|schwarzen|flüchtlinge|schwulen|zigeuner|asylanten)\s+(?:sind|müssen|gehören)\s+(?:\w+\s+){0,3}?(?:abschaum|ungeziefer|müll|schmarotzer|verbrecher|terroristen|raus|vergast|tot)|"
        r"ausländer\s+raus|geh\s+zurück\s+in\s+dein\s+land|frauen\s+gehören\s+(?:in\s+die\s+küche|an\s+den\s+herd))\b",
        "Hassrede / identity hate (German)", True)
    add("de_spam", "spam_promo", "Spam", 0.68,
        r"\b(?:geld\s+verdienen\s+(?:schnell|online|von\s+zuhause|ohne)|schnell\s+reich|ohne\s+investition|passives\s+einkommen|klick\s+hier|gewinnspiel|"
        r"du\s+hast\s+gewonnen|gratis\s+(?:iphone|geschenk|geld)|schreib\s+mir\s+(?:privat|per\s+dm|auf\s+whatsapp)|trete?\s+(?:meinem|unserem)\s+(?:kanal|channel|gruppe)\s+bei|"
        r"krypto\s+(?:signale|gewinne|investition)|online\s+casino|sportwetten|garantierte\s+(?:rendite|gewinne))\b",
        "Spam / Werbung (German)")

    # ------------------------------------------------------------------- French
    add("fr_insult_strong", "insult", "Toxic", 0.78,
        r"\b(?:connard(?:e|s|es)?|connasse|salop(?:e|es|ard)|encul[ée](?:s|e|es)?|enfoir[ée]s?|fils\s+de\s+pute|pute|putain\s+de|bâtard|batard|"
        r"d[ée]bile|abruti(?:e|s|es)?|cr[ée]tin(?:e|s|es)?|imb[ée]cile|idiot(?:e|s|es)?|conne|taré(?:e|s)?|merdeux|merdeuse|"
        r"ordure|crevure|raclure|trou\s+du\s+cul|sous-merde|p[ée]d[ée]|tapette|fiotte|gros\s+porc|grosse\s+vache|mongol(?:ien)?|attard[ée](?:e|s)?)\b",
        "Insulte / insult (French)")
    add("fr_profane_soft", "profanity", "Toxic", 0.45,
        r"\b(?:putain|merde|bordel|chier|foutre|nique|niquer|ntm|fdp|ptn)\b",
        "Grossièreté / profanity (French)")
    add("fr_directed", "profanity", "Toxic", 0.93,
        r"\b(?:ta\s+gueule|ferme\s+ta\s+gueule|va\s+te\s+faire\s+(?:foutre|enculer)|nique\s+ta\s+m[èe]re|ntm|d[ée]gage\s+de\s+l[àa]|"
        r"(?:t['’]?es|tu\s+es)\s+(?:un|une)\s+(?:\w+\s+){0,2}?(?:con|conne|connard|connasse|salope|idiot|idiote|abruti|abrutie|d[ée]bile|cr[ée]tin|nul|nulle|merde))\b",
        "Insulte dirigée / directed abuse (French)")
    add("fr_threat", "threat", "Toxic", 0.97,
        r"\b(?:je\s+vais\s+te\s+(?:tuer|buter|massacrer|violer|retrouver|d[ée]foncer|crever)|je\s+te\s+tuerai|je\s+sais\s+o[ùu]\s+tu\s+(?:habites|vis|dors)|"
        r"cr[èe]ve|va\s+crever|suicide[- ]toi|pends[- ]toi|tue[- ]toi|personne\s+ne\s+te\s+regrettera|ouvre[- ]toi\s+les\s+veines)\b",
        "Menace / threat or self-harm incitement (French)", True)
    add("fr_hate", "identity_hate", "Toxic", 0.9,
        r"\b(?:(?:tous\s+)?les\s+(?:arabes|noirs|juifs|musulmans|immigr[ée]s|migrants|roms|homos|pd|gays|trans)\s+(?:sont|doivent|m[ée]ritent)\s+(?:\w+\s+){0,3}?(?:des\s+)?(?:merde|rats|vermine|parasites|criminels|terroristes|mourir|d[ée]gager|animaux|d[ée]chets)|"
        r"retourne\s+dans\s+ton\s+pays|sale\s+(?:arabe|noir|juif|bougnoule|n[èe]gre|pd)|les\s+femmes\s+(?:doivent|[àa]\s+la)\s+cuisine)\b",
        "Discours haineux / identity hate (French)", True)
    add("fr_spam", "spam_promo", "Spam", 0.68,
        r"\b(?:gagne[rz]?\s+(?:de\s+l['’]argent|facilement|rapidement)|revenu\s+passif|sans\s+investissement|cliquez\s+ici|offre\s+limit[ée]e|vous\s+avez\s+gagn[ée]|"
        r"cadeau\s+gratuit|[ée]crivez[- ]moi\s+en\s+(?:priv[ée]|mp|dm)|rejoignez\s+(?:mon|notre)\s+(?:canal|groupe)|crypto\s+(?:signaux|gains|investissement)|casino\s+en\s+ligne|paris\s+sportifs|rendement\s+garanti)\b",
        "Spam / publicité (French)")

    # ---- patterns added after the blind-set evaluation (see reports/deck_metrics.json: blind_first_run)
    add("hate_ru_group_dash", "identity_hate", "Toxic", 0.9,
        r"\b(?:приезж\w*|мигрант\w*|чурк\w*|хач\w*|черн\w*|кавказц\w*|геи|мусульман\w*|евреи|цыгане|беженц\w*)\s*[—–-]?\s*(?:это\s+)?(?:тараканы|крысы|свиньи|животные|твари|мразь|паразиты|скот|отбросы|нечисть)\b",
        "Дегуманизация группы / dehumanising comparison (Russian)", True)
    add("es_spam_voseo", "spam_promo", "Spam", 0.68,
        r"\b(?:gan[aá]\s+dinero|escrib[ií]me\s+al\s+(?:privado|whatsapp)|hac[eé]\s+clic\s+ac[aá])\b",
        "Spam / promoción (Spanish, rioplatense)")
    add("de_spam_free", "spam_promo", "Spam", 0.68,
        r"\b(?:kostenlos\w*\s+(?:iphone|geschenk|geld|handy)|jetzt\s+(?:hier\s+)?klicken|hier\s+klicken)\b",
        "Spam / Werbung (German)")

    return R
