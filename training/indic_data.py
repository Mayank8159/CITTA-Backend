"""Original teaching dialogues. Fields are language, example questions, opening, detail."""

from backend.app.india import COURSE, READINGS

DATA = """
@sanchi|history|https://whc.unesco.org/en/list/524/
en|sanchi;what is sanchi;where is sanchi;what is sanchi famous for;great stupa at sanchi|Sanchi in Madhya Pradesh is known for its Buddhist monuments, especially the Great Stupa.|Its carved gateways tell stories connected with the Buddha.
hi|साँची;सांची;सांची का स्तूप;सांची कहाँ है;सांची क्यों प्रसिद्ध है|मध्य प्रदेश का साँची अपने बौद्ध स्मारकों, खासकर विशाल स्तूप के लिए प्रसिद्ध है।|स्तूप के द्वारों पर बुद्ध से जुड़ी कथाएँ उकेरी गई हैं।
mix|sanchi ka stupa;sanchi kahan hai;sanchi kyun famous hai;sanchi ke baare mein batao|Madhya Pradesh ka Sanchi apne Buddhist monuments, khaaskar Great Stupa ke liye famous hai.|Stupa ke gateways par Buddha se judi kahaniyan tarashi gayi hain.
@nalanda|history|https://whc.unesco.org/en/list/1502/
en|nalanda;nalanda university;what was nalanda;where is nalanda;where was ancient nalanda;nalanda mahavihara|Nalanda was a major Buddhist center of learning in present-day Bihar.|Students and scholars came from different parts of Asia to study there.
hi|नालंदा;नालंदा विश्वविद्यालय;प्राचीन नालंदा कहां है;नालंदा कहाँ था;नालंदा क्या था;नालन्दा|प्राचीन नालंदा आज के बिहार में बौद्ध शिक्षा का एक प्रमुख केंद्र था।|एशिया के अलग-अलग हिस्सों से विद्यार्थी और विद्वान यहाँ पढ़ने आते थे।
mix|nalanda kya tha;nalanda kahan tha;nalanda university kahan thi;nalanda ke bare me batao|Ancient Nalanda aaj ke Bihar mein Buddhist education ka ek bada center tha.|Asia ke alag-alag hisson se students aur scholars yahan padhne aate the.
@qutb|history|https://whc.unesco.org/en/list/233/
en|qutub minar;qutb minar;where is qutub minar;what is the qutb minar;how tall is qutub minar|The Qutb Minar is a tower in Delhi about 72.5 meters tall.|The tower is part of a complex that also contains the Iron Pillar.
hi|कुतुब मीनार;क़ुतुब मीनार;कुतुब मीनार कहाँ है;कुतुब मीनार कहां स्थित है;कुतुब मीनार की ऊंचाई|दिल्ली में स्थित कुतुब मीनार लगभग 72.5 मीटर ऊँची है।|इसके परिसर में लौह स्तंभ भी है।
mix|qutub minar kahan hai;qutub minar unchai kitni;qutub minar ki height;qutub minar kitni unchi hai|Delhi ki Qutub Minar ki height lagbhag 72.5 meters hai.|Isi complex mein Iron Pillar bhi hai.
@constitution|history|https://www.legislative.gov.in/static/uploads/2025/08/7af1daa22d65f9d04c00ae9b9aa5a799.pdf
en|when was the indian constitution adopted;when was the constitution of india adopted;indian constitution dates;indian constitution adoption date|India's Constituent Assembly adopted the Constitution on 26 November 1949.|Some provisions started immediately. Most came into effect on 26 January 1950.
hi|भारत का संविधान कब अपनाया गया;भारतीय संविधान कब बना;संविधान कब लागू हुआ;भारत का संविधान|भारत की संविधान सभा ने 26 नवंबर 1949 को संविधान अपनाया। इसके अधिकांश प्रावधान 26 जनवरी 1950 को लागू हुए।|कुछ प्रावधान संविधान अपनाते ही लागू हो गए थे।
mix|bharat ka samvidhan kab bana;constitution kab adopt hua;indian constitution kab lagu hua;samvidhan kab lagu hua|Constituent Assembly ne 26 November 1949 ko Constitution adopt kiya. Zyadaatar provisions 26 January 1950 ko lagu hue.|Kuch provisions adoption ke din hi lagu ho gaye the.
@ramayana|hinduism|https://pluralism.org/ramayana
en|ramayana;ramayan;what is the ramayana;who is ramayan author;who is author of ramayan;who wrote the ramayana;who was valmiki|The Ramayana is an epic about Rama and Sita. Its Sanskrit version is traditionally attributed to Valmiki.|The story has many regional versions and is also performed in plays and dance.
hi|रामायण;रामायण किसने लिखी;रामायण क्या है;रामायण का लेखक कौन है;वाल्मीकि रामायण|रामायण राम और सीता की कथा है। परंपरा के अनुसार संस्कृत रामायण के रचयिता वाल्मीकि हैं।|अलग-अलग भाषाओं में इस कथा के कई रूप हैं।
mix|ramayan kisne likhi;ramayana kya hai;ramayan kiske baare mein hai;ramayan ke writer|Ramayan Ram aur Sita ki kahani hai. Sanskrit version ke rachayita parampara ke mutabik Valmiki maane jaate hain.|Alag-alag languages mein is kahani ke kai versions hain.
@diwali|traditions|https://pluralism.org/divali
en|diwali;deepavali;what is diwali;why is diwali celebrated;festival of lights|Diwali is a festival of lights. Its meaning varies by community and region.|Many Hindus light lamps and worship Lakshmi. Jains remember Mahavira's liberation.
hi|दिवाली;दीपावली;दिवाली क्यों मनाते हैं;दीपावली क्या है|दीपावली रोशनी का त्योहार है। अलग-अलग समुदाय इसे अलग कारणों से मनाते हैं।|कई हिंदू लक्ष्मी पूजा करते हैं। जैन परंपरा में यह महावीर के निर्वाण की याद से जुड़ी है।
mix|diwali ka matlab;diwali kya hai;diwali kyu manate hain;deepawali kyun manayi jati hai|Diwali lights ka festival hai. Alag communities mein ise manane ke reasons alag hain.|Kai Hindu Lakshmi puja karte hain. Jain parampara mein ye Mahavira ke nirvan se judi hai.
@vesak|buddhism|https://www.un.org/en/observances/vesak-day
en|vesak;buddha purnima;what is vesak;why is buddha purnima celebrated|Vesak is a Buddhist festival remembering the Buddha's birth, awakening and passing.|Observances vary. Some communities mark these events on separate days.
hi|वेसाक;बुद्ध पूर्णिमा;बुद्ध पूर्णिमा क्यों मनाते हैं|कई बौद्ध समुदाय वेसाक पर बुद्ध के जन्म, ज्ञान प्राप्ति और महापरिनिर्वाण को याद करते हैं।|कुछ समुदाय इन घटनाओं को अलग-अलग दिनों पर याद करते हैं।
mix|vesak kya hai;buddha purnima kyu manate hain;buddh purnima kya hai|Vesak par kai Buddhist communities Buddha ka janm, enlightenment aur mahaparinirvan yaad karti hain.|Kuch communities in events ko alag dinon par yaad karti hain.
@paryushana|jainism|https://pluralism.org/paryushana-and-the-festival-of-forgiveness
en|paryushan;paryushana;what is paryushan;why do jains celebrate paryushana|Paryushana is a Jain observance centered on reflection, self-discipline and forgiveness.|Many participants ask forgiveness for harm they may have caused.
hi|पर्युषण;पर्युषण क्या है;जैन पर्युषण पर्व|पर्युषण जैन परंपरा में आत्मचिंतन, संयम और क्षमा का पर्व है।|कई लोग इस अवसर पर अपनी भूलों के लिए क्षमा माँगते हैं।
mix|paryushan kya hai;paryushan ka matlab;jain paryushan kyu manate hain|Paryushan Jain parampara mein self-reflection, sanyam aur forgiveness ka parv hai.|Kai log apni galtiyon ke liye maafi maangte hain.
@ashoka|history|ashoka
hi|अशोक;सम्राट अशोक;सम्राट अशोक कौन थे;अशोक कौन था;अशोक का इतिहास|अशोक तीसरी शताब्दी ईसा पूर्व के मौर्य सम्राट थे। उन्होंने बौद्ध धर्म को संरक्षण दिया।|उनके अभिलेखों में कलिंग युद्ध से हुई पीड़ा पर खेद व्यक्त किया गया है।
mix|ashoka kaun tha;samrat ashok kaun the;ashok ke baare me batao;ashoka ki history|Ashoka teesri sadi BCE ke Mauryan emperor the. Unhone Bauddh dharm ko support kiya.|Unke inscriptions mein Kalinga war se hui takleef par afsos dikhai deta hai.
@gandhi|history|mahatma gandhi
hi|गांधी;महात्मा गांधी कौन थे;गांधी जी कौन थे;महात्मा गाँधी|महात्मा गांधी भारत के स्वतंत्रता आंदोलन के प्रमुख नेताओं में से एक थे।|उन्होंने ब्रिटिश शासन के विरोध में अहिंसक प्रतिरोध पर ज़ोर दिया।
mix|gandhi ji kaun the;mahatma gandhi kaun the;gandhi ji ke baare mein batao|Mahatma Gandhi India ke freedom movement ke pramukh leaders mein se ek the.|Unhone British rule ke khilaf nonviolent resistance par zor diya.
@salt|history|salt march
hi|दांडी मार्च;दांडी यात्रा कब हुई;नमक सत्याग्रह क्या था;दांडी यात्रा|गांधी ने 1930 में ब्रिटिश नमक कानून को चुनौती देने के लिए दांडी यात्रा का नेतृत्व किया।|उन्होंने समुद्र तट पर नमक उठाकर कानून तोड़ा।
mix|dandi march kab hua;namak satyagraha kya tha;dandi yatra kisne ki|Gandhi ji ne 1930 mein British salt law ko challenge karne ke liye Dandi March lead kiya.|Unhone samundar ke kinare namak uthakar kanoon toda.
@independence|history|indian independence movement
hi|भारत कब आजाद हुआ;भारत को आजादी कब मिली;भारत कब स्वतंत्र हुआ;आजादी की तारीख|भारत 15 अगस्त 1947 को ब्रिटिश शासन से स्वतंत्र हुआ।|यह तारीख गणतंत्र दिवस से अलग है। भारत 26 जनवरी 1950 को गणतंत्र बना।
mix|bharat kab azad hua;india ko azaadi kab mili;india kab independent hua;bharat ko azadi kab mili|India ko 15 August 1947 ko British rule se azaadi mili.|Republic Day alag hai. India 26 January 1950 ko republic bana.
@hindu|hinduism|hinduism
hi|हिंदू धर्म;हिन्दू धर्म क्या है;हिंदू धर्म किसने शुरू किया;सनातन धर्म|हिंदू धर्म में दक्षिण एशिया से जुड़ी कई परंपराएँ हैं। इसका कोई एक संस्थापक नहीं है।|भक्ति, पूजा, अध्ययन और ध्यान इन परंपराओं के कुछ रूप हैं।
mix|hindu dharm kya hai;hinduism kya hai;hindu dharma kisne shuru kiya|Hinduism South Asia ki kai paramparaon ka samuh hai. Iska koi ek founder nahi hai.|Bhakti, puja, study aur meditation in paramparaon mein milte hain.
@gita|hinduism|bhagavad gita
hi|गीता;भगवद गीता;भगवद्गीता क्या है;गीता में किसका संवाद है|भगवद्गीता महाभारत में कृष्ण और अर्जुन के बीच का संवाद है।|इसमें कर्तव्य, कर्म, ज्ञान और भक्ति पर चर्चा होती है।
mix|gita kya hai;bhagavad gita kya hai;geeta mein kiski baat hai|Bhagavad Gita Mahabharat mein Krishna aur Arjun ke beech ka dialogue hai.|Ismein duty, karma, gyaan aur bhakti par charcha hoti hai.
@bhakti|hinduism|bhakti
hi|भक्ति;भक्ति क्या है;भक्ति का अर्थ|हिंदू परंपराओं में भक्ति का अर्थ ईश्वर के प्रति प्रेम और समर्पण है।|भजन गाना भक्ति का एक उदाहरण है।
mix|bhakti kya hai;bhakti ka matlab;bhakti ka arth kya hai|Hindu traditions mein bhakti ka matlab Ishwar ke prati prem aur dedication hai.|Bhajan gaana bhakti ka ek example hai.
@buddhism|buddhism|buddhism
hi|बौद्ध धर्म;बौद्ध धर्म क्या है;बौद्ध धर्म किसने शुरू किया|बौद्ध धर्म की शुरुआत प्राचीन दक्षिण एशिया में बुद्ध की शिक्षाओं से हुई।|इन शिक्षाओं में दुःख को समझने और उससे मुक्ति पाने के मार्ग बताए गए हैं।
mix|buddhism kya hai;bauddh dharm kya hai;baudh dharm kisne shuru kiya|Buddhism ki shuruaat pracheen South Asia mein Buddha ki teachings se hui.|In teachings mein dukh ko samajhne aur usse mukti paane ke raaste hain.
@buddha|buddhism|buddha
hi|बुद्ध;गौतम बुद्ध;गौतम बुद्ध कौन थे;बुद्ध कौन थे;सिद्धार्थ गौतम|सिद्धार्थ गौतम एक आध्यात्मिक शिक्षक थे जिन्हें बुद्ध कहा जाता है।|बौद्ध परंपरा के अनुसार उन्हें बोधगया में ज्ञान प्राप्त हुआ।
mix|buddha kaun the;gautam buddha kaun the;gautam buddh kaun tha|Siddhartha Gautama ek spiritual teacher the jinhe Buddha kaha jaata hai.|Buddhist tradition ke mutabik unhe Bodh Gaya mein enlightenment mila.
@truths|buddhism|four noble truths
hi|चार आर्य सत्य;चार आर्य सत्य क्या हैं;बौद्ध धर्म के चार सत्य|चार आर्य सत्य दुःख, उसके कारण, उसके अंत और अंत के मार्ग से जुड़े हैं।|बुद्ध ने तृष्णा को दुःख का एक कारण बताया।
mix|char arya satya kya hain;buddhism ke four noble truths kya hain;char arya satya|Four Noble Truths dukh, uske karan, uske ant aur ant ke raaste ko samjhate hain.|Buddha ne craving ko dukh ka ek karan bataya.
@jain|jainism|jainism
hi|जैन धर्म;जैन धर्म क्या है;जैन धर्म किसने शुरू किया|जैन धर्म में अहिंसा और आत्मा की मुक्ति पर विशेष बल दिया जाता है।|जैन परंपरा में किसी एक संस्थापक की जगह तीर्थंकरों की परंपरा मानी जाती है।
mix|jain dharm kya hai;jainism kya hai;jain dharma kisne shuru kiya|Jainism mein ahimsa aur aatma ki liberation par khaas zor diya jaata hai.|Jain tradition mein ek founder ki jagah Tirthankaron ki parampara maani jaati hai.
@mahavira|jainism|mahavira
hi|महावीर;महावीर कौन थे;भगवान महावीर कौन थे;वर्धमान महावीर|जैन परंपरा में महावीर को वर्तमान कालचक्र का 24वाँ तीर्थंकर माना जाता है।|उन्होंने संयम और जीवों के प्रति अहिंसा की शिक्षा दी।
mix|mahavir kaun the;bhagwan mahaveer kaun the;mahavira kaun tha|Jain parampara mein Mahavira ko is time cycle ka 24va Tirthankar maana jaata hai.|Unhone sanyam aur sabhi jeevon ke prati ahimsa ki shiksha di.
@hello|chat|-
hi|नमस्ते;नमस्कार;हैलो;हेलो|नमस्ते! आपका दिन कैसा चल रहा है?|हम आपके दिन के बारे में बात कर सकते हैं या कुछ नया सीख सकते हैं।
mix|namaste;namaskar;hello ji;namaste ji|Namaste! Aapka din kaisa ja raha hai?|Hum aapke din ke baare mein baat kar sakte hain ya kuch naya seekh sakte hain.
@well|chat|-
hi|कैसे हो;आप कैसे हैं;तुम कैसे हो|मैं आपकी मदद के लिए तैयार हूँ। आप कैसे हैं?|मेरी अपनी भावनाएँ नहीं हैं, लेकिन मैं आपकी बात सुन सकता हूँ।
mix|kaise ho;aap kaise hain;kaise ho aap;tum kaise ho|Main help ke liye ready hoon. Aap kaise hain?|Meri apni feelings nahi hain, lekin main aapki baat sun sakta hoon.
@thanks|chat|-
hi|धन्यवाद;शुक्रिया;बहुत धन्यवाद|आपका स्वागत है!|आप और क्या जानना चाहेंगे?
mix|dhanyavaad;dhanyawad;shukriya;thanks ji|Aapka swagat hai!|Aap aur kya jaanana chahenge?
@study|daily|-
hi|पढ़ाई कैसे करें;पढ़ाई कैसे करूं;परीक्षा की तैयारी कैसे करूं;परीक्षा की तैयारी कैसे करें;पढ़ाई के टिप्स|एक छोटा विषय पढ़ें। फिर किताब बंद करके उसे अपने शब्दों में समझाने की कोशिश करें।|जो बातें याद नहीं आईं, उनके सवाल बनाकर अगले दिन फिर से अभ्यास करें।
mix|padhai kaise karu;exam ki tayari kaise kare;study kaise karen;padhai ke tips|Ek chhota topic padho. Phir book band karke use apne words mein samjhao.|Jo points yaad nahi aaye, unke questions banao aur kal phir practice karo.
""".strip()


def lessons():
    for line in DATA.splitlines():
        if line.startswith("@"):
            key, domain, link = line[1:].split("|")
            if link == "-":
                link = None
            elif not link.startswith("https://"):
                link = READINGS[COURSE.index(link)]
        else:
            language, questions, answer, detail = line.split("|")
            yield key, domain, link, language, questions.split(";"), answer, detail
