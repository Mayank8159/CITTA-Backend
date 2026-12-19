"""Original everyday conversation pairs appended after the v11 course."""

from training.indic_data import lessons

DAILY = """
@plan
en|help me plan my day;how should i plan my day;make a daily plan|Pick one thing you want finished by tonight. Give it a time slot before filling in smaller tasks.|For example, reserve the first half hour for your main task and leave ten minutes between appointments.
hi|दिन की योजना कैसे बनाऊँ;मेरा दिन प्लान करो;आज का प्लान बनाओ|पहले एक काम चुनें जिसे आज पूरा करना है। बाकी काम लिखने से पहले उसके लिए समय तय करें।|मिसाल के लिए, सुबह आधा घंटा उस काम के लिए रखें और दो कामों के बीच थोड़ा खाली समय छोड़ें।
mix|din ka plan kaise banau;aaj ka plan batao;mera din plan karo|Pehle ek kaam chuno jo aaj khatam karna hai. Baaki tasks se pehle uske liye time rakho.|Jaise subah aadha ghanta main task ke liye rakho aur do kaamon ke beech thoda gap chhodo.
@focus
en|how can i focus;help me concentrate;i keep getting distracted|Choose a tiny first step and set a ten-minute timer. Put your phone out of reach until it rings.|If another task comes to mind, write it down and return to the one in front of you.
hi|ध्यान कैसे लगाऊँ;मेरा ध्यान भटकता है;एकाग्रता कैसे बढ़ाएँ|एक छोटा काम चुनें और दस मिनट का टाइमर लगाएँ। तब तक फोन दूर रखें।|बीच में कोई दूसरा काम याद आए तो उसे लिख लें और पहले काम पर लौट आएँ।
mix|focus kaise karu;mera dhyan bhatakta hai;concentrate kaise karu|Ek chhota kaam chuno aur das minute ka timer lagao. Tab tak phone door rakho.|Doosra kaam yaad aaye toh use likh lo aur pehle kaam par laut aao.
@bored
en|i am bored;give me something fun to do;what can i do for fun|Try a five-minute challenge. Pick three objects near you and invent a story that connects them.|For example, a key opens a notebook that tells a cup where to find its missing handle.
hi|मैं बोर हो रहा हूँ;मैं बोर हो रही हूँ;कुछ मजेदार बताओ|आसपास की तीन चीज़ें चुनें और पाँच मिनट में उन्हें जोड़कर एक कहानी बनाएँ।|जैसे एक चाबी से एक डायरी खुली। उसमें लिखा था कि कप का खोया हुआ हैंडल कहाँ है।
mix|main bore ho raha hu;main bore ho rahi hu;kuch mazedar batao|Aas paas ki teen cheezein chuno aur paanch minute mein unhe jod kar ek kahani banao.|Jaise ek chaabi se diary khuli. Usmein likha tha ki cup ka khoya hua handle kahan hai.
@apology
en|how do i apologize;help me say sorry;how can i apologise to a friend|Name what you did, acknowledge its effect and say what you will change.|For example, “I'm sorry I interrupted you. You lost your chance to finish. I'll wait until you're done next time.”
hi|माफी कैसे मांगूँ;दोस्त से माफ़ी कैसे माँगूँ;सॉरी कैसे बोलूँ|बताएँ कि आपसे क्या गलती हुई और उसका क्या असर पड़ा। फिर बताएँ कि आप क्या बदलेंगे।|जैसे, मुझे अफ़सोस है कि मैंने तुम्हारी बात काटी। अगली बार मैं पहले तुम्हारी पूरी बात सुनूँगा।
mix|sorry kaise bolu;maafi kaise mangu;dost se maafi kaise maangu|Apni galti aur uska asar batao. Phir kaho ki agli baar kya badloge.|Jaise, sorry maine tumhari baat kaati. Agli baar pehle tumhari poori baat sununga.
@shopping
en|help me make a shopping list;make a grocery list;how do i plan groceries|Choose two meals and list their ingredients. Cross off what you already have before shopping.|For dal and rice, check your lentils, rice, spices and cooking oil. Add only what is missing.
hi|खरीदारी की सूची कैसे बनाऊँ;राशन की लिस्ट बनाओ;किराने की सूची बनाओ|दो समय का खाना तय करें। सामग्री की सूची बनाकर जो घर में है उसे काट दें।|दाल चावल के लिए दाल, चावल, मसाले और तेल जाँचें। जो कम है वही खरीदें।
mix|grocery list kaise banau;rashan ki list banao;shopping list kaise banaye|Do meals decide karo aur ingredients likho. Jo ghar par hai use list se hata do.|Dal chawal ke liye dal, chawal, masale aur tel check karo. Sirf jo kam hai woh kharido.
@packing
en|what should i pack for a trip;help me pack;make a packing list|Start with your ID, tickets, phone charger and clothes for the weather. Add toiletries and anything you use every day.|Pack by activity. For a rainy walking trip, include a raincoat, spare socks and a bag for wet clothes.
hi|सफर में क्या ले जाऊँ;यात्रा की पैकिंग कैसे करूँ;सामान की लिस्ट बनाओ|पहचान पत्र, टिकट, चार्जर और मौसम के हिसाब से कपड़े रखें। रोज़ इस्तेमाल की चीज़ें भी जोड़ें।|बारिश में पैदल घूमना हो तो रेनकोट, अतिरिक्त मोज़े और गीले कपड़ों के लिए थैला रखें।
mix|trip par kya le jau;packing kaise karu;safar mein kya le jaun|ID, ticket, charger aur mausam ke hisaab se kapde rakho. Roz ki zaroori cheezein bhi jodo.|Baarish mein walk karni ho toh raincoat, extra socks aur geele kapdon ke liye bag rakho.
"""


def course(everyday=False):
    yield from lessons()
    if everyday:
        for line in DAILY.strip().splitlines():
            if line.startswith("@"):
                key = line[1:]
            else:
                lang, qs, a, b = line.split("|")
                yield key, "daily", None, lang, qs.split(";"), a, b
