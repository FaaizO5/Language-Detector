"""Build the project-authored bilingual synthetic corpus. Run from any folder."""

import csv
import random
from pathlib import Path

# English and Urdu topic phrases, grouped by theme. Every group has 20 topics.
TOPICS = [
    """the school library|اسکول کی لائبریری
    the science fair|سائنس کی نمائش
    the morning assembly|صبح کی اسمبلی
    the computer lab|کمپیوٹر کی تجربہ گاہ
    the class timetable|جماعت کا اوقات نامہ
    the history exam|تاریخ کا امتحان
    the homework policy|گھر کے کام کی پالیسی
    the scholarship form|وظیفے کا فارم
    the library card|لائبریری کا کارڈ
    the reading club|مطالعے کی انجمن
    the mathematics contest|ریاضی کا مقابلہ
    the spelling exercise|املا کی مشق
    the group project|اجتماعی منصوبہ
    the museum visit|عجائب گھر کی سیر
    the essay competition|مضمون نویسی کا مقابلہ
    the school calendar|اسکول کا سالانہ کیلنڈر
    the art lesson|مصوری کا سبق
    the school debate|اسکول کا مباحثہ
    the geography assignment|جغرافیے کا کام
    the student exhibition|طلبہ کی نمائش""",
    """the bus timetable|بس کے اوقات
    the train reservation|ریل کی پیشگی بکنگ
    the road repairs|سڑک کی مرمت
    the city map|شہر کا نقشہ
    the airport shuttle|ہوائی اڈے کی بس
    the bicycle route|سائیکل کا راستہ
    the parking permit|گاڑی کھڑی کرنے کی اجازت
    the station entrance|ریلوے اسٹیشن کا دروازہ
    the ferry crossing|کشتی کا راستہ
    the ticket office|ٹکٹ گھر
    the mountain trail|پہاڑی پگڈنڈی
    the village bridge|گاؤں کا پل
    the delivery van|سامان پہنچانے والی گاڑی
    the traffic signal|ٹریفک کا اشارہ
    the motorway exit|موٹروے کا خارجی راستہ
    the weekend trip|ہفتے کے آخر کا سفر
    the taxi fare|ٹیکسی کا کرایہ
    the railway platform|ریل کا پلیٹ فارم
    the pedestrian path|پیدل چلنے والوں کا راستہ
    the school bus|اسکول کی بس""",
    """the neighborhood garden|محلے کا باغ
    the rain forecast|بارش کی پیش گوئی
    the drinking water supply|پینے کے پانی کی فراہمی
    the tree planting campaign|شجر کاری کی مہم
    the river cleanup|دریا کی صفائی
    the morning fog|صبح کی دھند
    the local wildlife|مقامی جنگلی حیات
    the community recycling program|محلے کا بازیافت پروگرام
    the summer heat|گرمیوں کی تپش
    the canal water level|نہر کے پانی کی سطح
    the park renovation|پارک کی بحالی
    the soil quality|مٹی کا معیار
    the seasonal rainfall|موسمی بارش
    the rooftop solar panels|چھت پر شمسی تختیاں
    the bird sanctuary|پرندوں کی پناہ گاہ
    the village pond|گاؤں کا تالاب
    the vegetable garden|سبزیوں کی کیاری
    the nature reserve|قدرتی محفوظ علاقہ
    the winter snowfall|سردیوں کی برف باری
    the public water tank|عوامی پانی کی ٹینکی""",
    """the family dinner|خاندان کا عشائیہ
    the tea stall|چائے کی دکان
    the breakfast menu|ناشتے کی فہرست
    the recipe book|ترکیبوں کی کتاب
    the fruit basket|پھلوں کی ٹوکری
    the lunch box|دوپہر کے کھانے کا ڈبہ
    the grocery list|سودے کی فہرست
    the kitchen cupboard|باورچی خانے کی الماری
    the evening meal|شام کا کھانا
    the bakery order|بیکری کا آرڈر
    the vegetable soup|سبزیوں کا شوربہ
    the dining table|کھانے کی میز
    the market receipt|بازار کی رسید
    the picnic basket|سیر کے لیے کھانے کی ٹوکری
    the bread delivery|ڈبل روٹی کی ترسیل
    the meal plan|کھانے کا منصوبہ
    the cooking class|کھانا پکانے کی جماعت
    the milk bottle|دودھ کی بوتل
    the dinner invitation|رات کے کھانے کی دعوت
    the lunch break|دوپہر کے کھانے کا وقفہ""",
    """the book festival|کتابوں کا میلہ
    the cricket match|کرکٹ کا مقابلہ
    the music rehearsal|موسیقی کی مشق
    the community hall|محلے کی اجتماع گاہ
    the heritage walk|تاریخی مقامات کی سیر
    the craft workshop|دست کاری کی کارگاہ
    the charity sale|فلاحی فروخت
    the public lecture|عوامی لیکچر
    the poetry reading|شاعری کی محفل
    the health awareness campaign|صحت کی آگاہی مہم
    the volleyball tournament|والی بال کا ٹورنامنٹ
    the local newspaper|مقامی اخبار
    the art gallery|تصویری نمائش گاہ
    the evening concert|شام کی موسیقی کی محفل
    the chess club|شطرنج کی انجمن
    the theater performance|ڈرامے کی پیش کش
    the neighborhood meeting|محلے کا اجلاس
    the book donation drive|کتابوں کے عطیے کی مہم
    the Eid gathering|عید کی محفل
    the town sports complex|شہر کا ورزشی مرکز""",
]

PATTERNS = [
    """Is there an update on {}?|کیا {} کے بارے میں کوئی نئی خبر ہے؟
    I asked the teacher about {}.|میں نے استاد سے {} کے بارے میں پوچھا۔
    We can discuss {} after class.|ہم جماعت ختم ہونے کے بعد {} کے بارے میں بات کر سکتے ہیں۔
    Take notes when the principal speaks about {}.|جب صدر مدرس {} کے بارے میں بات کریں تو اہم نکات لکھ لیجیے۔
    Where can I find information about {}?|مجھے {} کے بارے میں معلومات کہاں مل سکتی ہیں؟
    Tell your classmates what you learned about {}.|اپنے ہم جماعتوں کو بتائیے کہ آپ نے {} کے بارے میں کیا سیکھا۔
    The latest bulletin includes a short note about {}.|تازہ اعلانات میں {} کے بارے میں ایک مختصر اطلاع ہے۔
    Please check {}.|براہ کرم {} دیکھ لیجیے۔
    Nobody in our study group had heard about {} before Monday.|پیر سے پہلے ہمارے مطالعاتی گروہ میں کسی نے {} کے بارے میں نہیں سنا تھا۔
    Before the final bell rang, the teacher asked everyone to share one question about {}.|آخری گھنٹی بجنے سے پہلے استاد نے سب سے کہا کہ وہ {} کے بارے میں ایک ایک سوال پوچھیں۔""",
    """Can you check {}?|کیا آپ {} دیکھ سکتے ہیں؟
    I called the information desk about {}.|میں نے {} کے بارے میں معلوماتی دفتر کو فون کیا۔
    We talked about {} while waiting outside.|باہر انتظار کرتے وقت ہم نے {} کے بارے میں بات کی۔
    Could you send me the details about {} before we leave?|کیا آپ روانگی سے پہلے مجھے {} کی تفصیل بھیج سکتے ہیں؟
    The local newspaper published a short item about {}.|مقامی اخبار نے {} کے بارے میں ایک مختصر خبر شائع کی۔
    Nobody on the phone could answer my question about {}.|فون پر کوئی بھی {} کے بارے میں میرے سوال کا جواب نہیں دے سکا۔
    Remember to check {} tomorrow.|کل {} دیکھنا یاد رکھیے گا۔
    Where should I ask about {}?|مجھے {} کے بارے میں کہاں پوچھنا چاہیے؟
    There is a note about {} on the office door.|دفتر کے دروازے پر {} کے بارے میں ایک اطلاع لگی ہے۔
    Before setting off next week, our group will confirm the latest information about {}.|اگلے ہفتے روانگی سے پہلے ہمارا گروہ {} کے بارے میں تازہ معلومات کی تصدیق کرے گا۔""",
    """What do we know about {}?|ہم {} کے بارے میں کیا جانتے ہیں؟
    The radio report mentioned {} this morning.|آج صبح ریڈیو کی رپورٹ میں {} کا ذکر ہوا۔
    Have you read the notice about {}?|کیا آپ نے {} کے بارے میں اطلاع پڑھی ہے؟
    The volunteers shared three observations about {}.|رضاکاروں نے {} کے بارے میں اپنے تین مشاہدات بیان کیے۔
    Ask the council for a report about {}.|بلدیہ سے {} کے بارے میں رپورٹ مانگیے۔
    Residents raised several useful questions about {} at the meeting.|اجلاس میں رہائشیوں نے {} کے بارے میں کئی مفید سوال اٹھائے۔
    Write a few lines about {}.|{} کے بارے میں چند سطریں لکھیے۔
    We heard about {} yesterday.|ہم نے کل {} کے بارے میں سنا تھا۔
    I wonder whether the radio will give another update about {}.|میں سوچ رہا ہوں کہ کیا ریڈیو پر {} کے بارے میں پھر کوئی خبر آئے گی۔
    After comparing their notes, the two neighbors agreed to request more information about {}.|اپنے نوٹ ملانے کے بعد دونوں پڑوسیوں نے {} کے بارے میں مزید معلومات مانگنے کا فیصلہ کیا۔""",
    """Did you check {}?|کیا آپ نے {} دیکھا؟
    Please leave me a note about {}.|براہ کرم میرے لیے {} کے بارے میں ایک پرچی چھوڑ دیجیے۔
    My sister asked about {} as soon as she came home.|میری بہن نے گھر آتے ہی {} کے بارے میں پوچھا۔
    We still need to make a decision about {}.|ہمیں ابھی {} کے بارے میں فیصلہ کرنا ہے۔
    What did you say about {}?|آپ نے {} کے بارے میں کیا کہا؟
    Could we talk about {} after lunch?|کیا ہم دوپہر کے کھانے کے بعد {} کے بارے میں بات کر سکتے ہیں؟
    I wrote down your suggestion about {}.|میں نے {} کے بارے میں آپ کی تجویز لکھ لی ہے۔
    He called about {}.|اس نے {} کے بارے میں فون کیا تھا۔
    Please call me if you hear anything new about {} this evening.|اگر آج شام {} کے بارے میں کوئی نئی بات سنیں تو مجھے فون کیجیے گا۔
    After everyone arrived, we sat near the window and discussed {} for a few quiet minutes.|جب سب پہنچ گئے تو ہم کھڑکی کے پاس بیٹھے اور کچھ دیر اطمینان سے {} کے بارے میں بات کی۔""",
    """There is news about {}.|{} کے بارے میں خبر ہے۔
    What did the organizers say about {}?|منتظمین نے {} کے بارے میں کیا کہا؟
    At the meeting I took notes on a discussion about {}.|اجلاس میں میں نے {} کے بارے میں ہونے والی گفتگو کے اہم نکات لکھے۔
    We shared the announcement about {} with our neighbors.|ہم نے {} کے بارے میں اعلان اپنے پڑوسیوں کو بھی سنایا۔
    Who can answer questions about {}?|{} کے بارے میں سوالوں کے جواب کون دے سکتا ہے؟
    The community center posted information about {}.|کمیونٹی مرکز نے {} کے بارے میں معلومات آویزاں کیں۔
    Will there be another announcement about {} next week?|کیا اگلے ہفتے {} کے بارے میں ایک اور اعلان ہوگا؟
    I read about {} in a brochure.|میں نے ایک کتابچے میں {} کے بارے میں پڑھا۔
    Do you remember the conversation we had about {} on Friday?|کیا آپ کو یاد ہے کہ جمعے کو ہم نے {} کے بارے میں کیا بات کی تھی؟
    Several neighbors stayed after the meeting to share their ideas about {} with the committee.|کئی پڑوسی اجلاس کے بعد بھی رکے تاکہ وہ کمیٹی کو {} کے بارے میں اپنی تجاویز دے سکیں۔""",
]


def paired_lines(block):
    return [line.strip().split("|") for line in block.splitlines()]


def main():
    rows = []
    for topic_group, pattern_group in zip(TOPICS, PATTERNS, strict=True):
        topics = paired_lines(topic_group)
        patterns = paired_lines(pattern_group)
        for en_topic, ur_topic in topics:
            for en_pattern, ur_pattern in patterns:
                rows.append((en_pattern.format(en_topic), "English"))
                rows.append((ur_pattern.format(ur_topic), "Urdu"))
    assert len(rows) == len({sentence for sentence, _ in rows}) == 2000
    random.Random(42).shuffle(rows)
    with Path(__file__).with_name("dataset.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["text", "language"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
