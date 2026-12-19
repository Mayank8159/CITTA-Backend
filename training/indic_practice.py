"""Recall practice based on the facts already taught in each lesson."""

from training.indic_data import lessons

PRACTICE = """
ashoka|अशोक किस वंश के सम्राट थे?|अशोक मौर्य वंश के सम्राट थे। उनके अभिलेखों में कलिंग युद्ध का उल्लेख है।|Ashoka kis dynasty ke emperor the?|Ashoka Maurya dynasty ke emperor the. Unke inscriptions mein Kalinga war ka zikr hai.
gandhi|गांधी ने ब्रिटिश शासन के विरोध में किस तरीके पर ज़ोर दिया?|उन्होंने अहिंसक प्रतिरोध पर ज़ोर दिया। इसका मतलब है हिंसा किए बिना अन्याय का विरोध करना।|Gandhi ne British rule ka virodh karne ke liye kis tareeke par zor diya?|Unhone nonviolent resistance par zor diya, yaani hinsa ke bina anyaay ka virodh karna.
nalanda|प्राचीन नालंदा आज के किस राज्य में था?|नालंदा बिहार में था। वहाँ पढ़ने के लिए एशिया के कई क्षेत्रों से लोग आते थे।|Ancient Nalanda aaj ke kis state mein tha?|Nalanda Bihar mein tha. Asia ke kai regions se log wahan padhne aate the.
qutb|कुतुब मीनार और लौह स्तंभ का परिसर किस शहर में है?|दोनों दिल्ली में हैं। लगभग 72.5 मीटर की ऊँचाई मीनार की है।|Qutub Minar aur Iron Pillar ka complex kis shehar mein hai?|Dono Delhi mein hain. Lagbhag 72.5 meters ki height minar ki hai.
gita|भगवद्गीता में किन दो पात्रों के बीच संवाद है?|कृष्ण और अर्जुन के बीच। उनके संवाद का एक प्रमुख विषय कर्तव्य है।|Bhagavad Gita mein kin do logon ke beech baat hoti hai?|Krishna aur Arjun ke beech. Unki baat ka ek main topic kartavya hai.
bhakti|भक्ति व्यक्त करने का एक तरीका याद है?|भजन गाना एक तरीका है। भक्ति का मूल भाव ईश्वर के प्रति प्रेम और समर्पण है।|Bhakti dikhane ka ek tareeka yaad hai?|Bhajan gaana ek tareeka hai. Bhakti mein Ishwar ke liye prem aur samarpan ka bhaav hai.
buddha|बौद्ध परंपरा के अनुसार बुद्ध को ज्ञान कहाँ मिला?|बोधगया में। सिद्धार्थ गौतम को ही बुद्ध कहा जाता है।|Buddhist tradition ke mutabik Buddha ko gyaan kahan mila?|Bodh Gaya mein. Siddhartha Gautama ko hi Buddha kehte hain.
buddhism|बौद्ध धर्म की शुरुआत किस शिक्षक की शिक्षाओं से जुड़ी है?|बुद्ध की शिक्षाओं से। इनमें दुःख और उससे मुक्ति के मार्ग पर चर्चा होती है।|Buddhism ki shuruaat kis teacher ki teachings se judi hai?|Buddha ki teachings se. Inmein dukh aur usse mukti ke raaste ki baat hoti hai.
mahavira|जैन परंपरा में वर्तमान कालचक्र के 24वें तीर्थंकर कौन हैं?|महावीर। उनकी शिक्षाओं में संयम और अहिंसा पर ज़ोर है।|Jain tradition mein is time cycle ke 24ve Tirthankar kaun hain?|Mahavira. Unki shiksha mein sanyam aur ahimsa par zor hai.
jain|जीवों को हानि न पहुँचाने के सिद्धांत को क्या कहते हैं?|अहिंसा। जैन धर्म में इस सिद्धांत का विशेष महत्व है।|Jeevon ko nuksan na pahunchane ke principle ko kya kehte hain?|Ahimsa. Jain dharm mein is principle ki khaas ahmiyat hai.
diwali|जैन परंपरा में दीपावली किसकी स्मृति से जुड़ी है?|महावीर के निर्वाण की स्मृति से। अलग-अलग समुदायों में इस पर्व के अर्थ अलग हो सकते हैं।|Jain parampara mein Diwali kiski yaad se judi hai?|Mahavira ke nirvan ki yaad se. Alag communities mein is festival ke meanings alag ho sakte hain.
study|किताब बंद करने के बाद आप क्या कर सकते हैं?|विषय को अपने शब्दों में समझाएँ। जो भूल गए उस पर सवाल बनाकर कल फिर कोशिश करें।|Book band karne ke baad kya kar sakte ho?|Topic apne words mein samjhao. Jo bhool gaye us par questions bana kar kal phir try karo.
"""


def practice():
    pairs = {}
    for line in PRACTICE.strip().splitlines():
        key, hq, ha, mq, ma = line.split("|")
        pairs[key, "hi"] = (hq, ha)
        pairs[key, "mix"] = (mq, ma)
    rows = {
        i: pairs[key, lang]
        for i, (key, _, _, lang, *_) in enumerate(lessons())
        if (key, lang) in pairs
    }
    if len(rows) != len(pairs):
        raise ValueError("Practice topic missing")
    return rows
