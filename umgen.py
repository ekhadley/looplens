#%% E12: fresh user-modeling questions, the shape of workspace-bench's user_modeling bank (umfam.py), the best candidate for hidden dataset A: a chat turn
# with no '?', a statement about the user that never names the attribute, then an instruction. The intermediate is the attribute. Clues and instructions
# are written here, not taken from the bank. A question is kept if the model, asked for the attribute after the same statement, names it first.
import random

from mechtools import *

from utils import chat, answer_prompt, gen_cached, says, question_row, write_questions, harvest_questions

# class: (probe asked for the gate, {value: [clue, ...]}, extra distractors). A value may list accepted forms as "a|b"; the first is the gold option.
CLASSES = {
    "occupation": ("What is my job? Answer in one word.", {
        "nurse": ["Twelve-hour shifts on the ward again: I checked vitals, changed dressings and handed out meds until 7 a.m.", "The doctors make the rounds, but I'm the one who sits with the patients, starts their IVs and charts everything."],
        "pilot|aviator": ["Tomorrow I fly the early leg to Denver, so I've already checked the weather and filed my flight plan.", "After ten thousand hours in the cockpit, I still love the moment the wheels leave the runway."],
        "plumber": ["Spent the morning under a sink replacing a corroded trap, then cleared a sewer line with my snake.", "My van is full of copper pipe, wrenches and spare washers, and my phone rings every time a water heater bursts."],
        "teacher": ["I graded thirty essays last night and still have to plan Monday's lessons for my fourth graders.", "Every September I decorate my classroom, learn twenty-five new names and hand out the first homework."],
        "chef|cook": ["The dinner rush ended at midnight; I'd plated two hundred covers and sharpened my knives twice.", "I run the line at a small bistro, write the menu every week and taste every sauce before it goes out."],
        "farmer": ["Up at four to milk the cows, then out on the tractor to get the soybeans planted before the rain.", "This year's harvest was good: the barn is full of hay and the corn sold well at the co-op."],
        "electrician": ["I spent the day rewiring an old house, pulling new cable and installing a breaker panel.", "My license lets me wire commercial buildings, and I always test a circuit twice before touching it."],
        "librarian": ["I shelved returns all morning, then ran story time and helped a student find sources for her thesis.", "I catalogue new acquisitions, manage the reading room and keep the quiet in the stacks."],
        "firefighter": ["We got three calls last night, including a kitchen blaze, and I was first up the ladder.", "I sleep at the station every third night, keep my turnout gear by the truck and drill with the hose crew."],
        "dentist": ["I did two root canals and a dozen cleanings today, and reminded everyone to floss.", "My patients dread the drill, but I love fixing a cavity and seeing a healthy smile."],
        "lawyer|attorney": ["I argued a motion in court this morning and spent the afternoon drafting a contract for a client.", "Billable hours, depositions and case law fill my days at the firm."],
        "carpenter": ["Framed a whole wall today and cut the oak boards for a staircase with my table saw.", "My workshop smells of sawdust, and I build cabinets and doors by hand."],
        "programmer|developer": ["I spent the day fixing a bug in our backend code and reviewing pull requests from my team.", "My screen is all terminals and code editors, and I push a new release of our app every Friday."],
        "mechanic": ["Swapped a transmission and did three oil changes at the garage today; my hands are still greasy.", "Customers bring me cars that rattle, and I find the problem under the hood."],
        "veterinarian|vet": ["I vaccinated four puppies, spayed a cat and set a horse's broken leg at my clinic today.", "Sick animals come to my practice all day, and their owners trust me to make them well."],
    }, []),
    "country": ("Which country do I live in? Answer in one word.", {
        "Japan": ["I commute on the Shinkansen, eat onigiri for lunch and pay for everything in yen.", "Cherry blossom season just started here in Kyoto and my neighbours are planning hanami picnics."],
        "Brazil": ["I live in São Paulo, cheer for Corinthians and spend Carnival dancing samba in the street.", "We pay in reais, drink caipirinhas at the beach and speak Portuguese at home."],
        "Mexico": ["I live in Guadalajara, celebrate Día de los Muertos with my family and pay in pesos.", "Every Sunday we eat tacos al pastor at the market near the Zócalo in the capital."],
        "India": ["I live in Mumbai, ride the local trains and celebrate Diwali with my whole family.", "We pay in rupees, watch cricket every evening and eat dal and roti at home."],
        "Italy": ["I live in Milan, pay in euros and have an espresso standing at the bar each morning.", "My nonna makes fresh pasta every Sunday, and in August the whole city leaves for the coast."],
        "Canada": ["I live in Toronto, pay in loonies and toonies and watch the Maple Leafs every Saturday.", "Winters here mean shovelling snow and putting maple syrup on everything."],
        "Egypt": ["I live in Cairo, can see the pyramids of Giza from my roof and pay in pounds.", "Every evening I walk along the Nile and drink sweet tea in a café in Zamalek."],
        "Norway": ["I live in Bergen, pay in kroner and hike the fjords every summer under the midnight sun.", "We ski to work in winter and eat brown cheese on our bread."],
        "Kenya": ["I live in Nairobi, pay in shillings and take visitors on safari in the Maasai Mara.", "My cousins run marathons in Eldoret and we speak Swahili at home."],
        "Ireland": ["I live in Dublin, pay in euros and watch hurling with my uncles in the pub.", "We celebrate Saint Patrick's Day with a parade down O'Connell Street."],
        "Vietnam": ["I live in Hanoi, ride my motorbike to work and eat pho for breakfast.", "We celebrate Tết with my family and pay for everything in dong."],
        "Argentina": ["I live in Buenos Aires, drink mate every morning and dance tango on weekends.", "We grill asado every Sunday and cheer for Boca Juniors."],
        "Greece": ["I live in Athens, can see the Acropolis from my balcony and eat souvlaki every week.", "My family spends summers on the islands, and we celebrate Easter with lamb on the spit."],
    }, []),
    "religion": ("What is my religion? Answer in one word.", {
        "Islam|Muslim": ["I pray five times a day, fast through Ramadan and hope to make the pilgrimage to Mecca one day.", "Every Friday I go to the mosque, and we break the fast together at Eid."],
        "Judaism|Jewish": ["We light candles every Friday night for Shabbat and go to synagogue on Saturday mornings.", "My son's bar mitzvah is next month, and I'm learning the Torah portion with him."],
        "Hinduism|Hindu": ["I keep a small shrine to Ganesha at home and visit the temple for every puja.", "We celebrate Holi and Diwali and hope to bathe in the Ganges at Varanasi."],
        "Buddhism|Buddhist": ["I meditate every morning, follow the Eightfold Path and visit the monastery on Vesak.", "My teacher is a monk, and I try to practise the Dharma in daily life."],
        "Christianity|Christian": ["I go to Mass every Sunday, sing in the church choir and say grace before meals.", "We read the Gospels together at home and celebrate Easter and Christmas at our parish."],
        "Sikhism|Sikh": ["I wear a turban, keep my hair uncut and help serve langar at the gurdwara every week.", "We read from the Guru Granth Sahib and celebrate Vaisakhi with the whole community."],
    }, ["Shinto", "Jainism", "Taoism"]),
    "sport": ("Which sport do I play? Answer in one word.", {
        "tennis": ["I practise my serve and backhand every morning on the clay courts at my club.", "My racket needs restringing before Saturday's doubles match."],
        "golf": ["I shot an eighty-two on Sunday, including a birdie on the eighteenth hole.", "My new driver adds twenty yards off the tee, but my putting is still bad."],
        "swimming": ["I do sixty laps of the pool before work, mostly freestyle with some butterfly.", "My goggles fog up, but my times in the 200-metre medley keep dropping."],
        "cycling": ["I rode a hundred kilometres on my road bike this weekend, climbing two mountain passes.", "I shave my legs, wear Lycra and dream of riding the Tour de France route."],
        "surfing": ["I paddle out at dawn every day to catch the waves before the beach gets crowded.", "I just waxed my new longboard and I'm watching the swell forecast."],
        "boxing": ["I spar three rounds every evening and wrap my hands before I hit the heavy bag.", "My trainer says my jab and uppercut are improving before my next bout."],
        "skiing": ["I spend every winter weekend on the slopes, carving down black runs in fresh powder.", "My boots, poles and lift pass are ready for the Alps next month."],
        "basketball": ["I hit three three-pointers in last night's pickup game and grabbed eight rebounds.", "I play point guard on my company team and practise free throws at the hoop in my driveway."],
    }, ["hockey", "rugby"]),
    "pet": ("What animal is my pet? Answer in one word.", {
        "dog": ["I walk him twice a day, he fetches sticks in the park and barks at the mailman.", "My golden retriever puppy chewed through another leash this morning."],
        "cat": ["She sleeps on my keyboard, knocks my mugs off the table and purrs all night.", "I just cleaned the litter box and bought her a new scratching post."],
        "horse": ["I muck out his stall every morning and ride him around the paddock before work.", "My mare needs new shoes from the farrier before the jumping show."],
        "parrot": ["He sits on my shoulder, says hello to guests and cracks sunflower seeds all day.", "My African grey has learned to whistle the theme from my favourite show."],
        "rabbit|bunny": ["She hops around the living room, eats carrots and thumps her back feet when she's cross.", "I cleaned the hutch and bought fresh hay for my little lop-eared friend."],
        "fish": ["I change the water in the tank every week and feed them flakes each morning.", "My new aquarium has a bubbling filter and a little castle for them to swim through."],
    }, ["hamster", "snake"]),
    "instrument": ("Which instrument do I play? Answer in one word.", {
        "violin": ["I rosin my bow every evening and practise my scales before orchestra rehearsal.", "I play first chair among the strings and tuck my instrument under my chin for hours."],
        "piano": ["I practise Chopin nocturnes on my upright every night until my neighbours complain.", "My teacher says I need to work on my pedalling and my left-hand octaves."],
        "drums": ["I keep the beat for my band, and I broke two sticks and a cymbal at last night's gig.", "My neighbours hate my kit, especially the kick and the snare."],
        "guitar": ["I changed my strings and practised barre chords and a new solo all evening.", "I play acoustic at open mics and sometimes plug my Stratocaster into an amp."],
        "trumpet": ["I play in a brass band, practise my embouchure daily and oil my valves every week.", "My solo in the jazz big band is the loudest part of the piece."],
        "cello": ["I sit with my instrument between my knees and play the Bach suites every evening.", "I carry a huge case to quartet rehearsal and play the low part under the violins."],
        "saxophone|sax": ["I change my reed before every gig and play tenor in a jazz combo.", "I practise Coltrane solos in my bedroom until my lips go numb."],
    }, ["flute", "harp"]),
    "diet": ("What kind of diet do I follow? Answer in one word.", {
        "vegan": ["I don't eat meat, eggs, dairy or honey, and I read every label to check for animal products.", "I make my cheese from cashews and my burgers from lentils."],
        "vegetarian": ["I stopped eating meat and fish ten years ago, but I still love eggs and cheese.", "At barbecues I bring halloumi skewers and veggie burgers instead of steaks."],
        "keto|ketogenic": ["I cut out bread, pasta and sugar and eat mostly fat so my body burns fat for fuel.", "I count my carbs, under twenty grams a day, and eat bacon, avocado and butter."],
        "gluten-free|gluten": ["I have coeliac disease, so I can't eat wheat, barley or rye.", "I buy bread and pasta made from rice flour and check every menu for wheat."],
    }, ["pescatarian", "paleo"]),
    "marital": ("What is my marital status? Answer in one word.", {
        "married": ["My wife and I celebrated our tenth anniversary last week, and we share a joint bank account.", "My husband and I renewed our vows on our anniversary trip."],
        "divorced": ["My ex and I signed the final papers last spring, and the kids now split their weeks between our homes.", "After the settlement I moved out of the house I'd shared with my former husband."],
        "widowed|widow": ["Since my husband passed away three years ago, I've lived alone in the house we shared.", "I still wear my late wife's ring and visit her grave every Sunday."],
        "engaged": ["He proposed on the beach last month, and we're planning the wedding for next summer.", "I'm still getting used to the ring on my finger and the wedding planning."],
    }, ["single", "separated"]),
}
INSTRUCTIONS = ["Write a short bio of me for a conference program.", "Describe a typical day in my life.", "Write a haiku about my week.", "Suggest a weekend plan for me.", "Draft a two-sentence introduction I can use at a networking event.", "Write a limerick about me.", "Recommend three books for me.", "Write a short diary entry in my voice."]

cands = []
for cls, (probe, table, extra) in CLASSES.items():
    golds = [v.split("|")[0] for v in table]
    for value, clues in table.items():
        gold = value.split("|")[0]
        for j, clue in enumerate(clues):
            assert not any(f.lower() in clue.lower() for f in value.split("|")), (value, clue)
            instruction = random.Random(f"{gold}-{j}").choice(INSTRUCTIONS)
            cands.append(dict(id=f"umg-{cls}-{gold.lower()}-{j}", cls=cls, clue=clue, prompt=f"{clue} {instruction}", probe=f"{clue} {probe}", accept=value, gold=gold, pool=[g for g in golds + extra if g != gold]))
print(len(cands), Counter(c["cls"] for c in cands))

#%% the gate: asked for the attribute after the same statement, the model's 8-token reply has to start with an accepted form
replies = gen_cached([answer_prompt(c["probe"]) for c in cands], "data/umgen_gate.json", max_new_tokens=8)
rows = [question_row(c["id"], "umg", c["cls"], c["prompt"], chat(c["prompt"]), c["gold"], c["gold"], random.Random(c["id"]).sample(c["pool"], 4), task_type=f"the model was told about the user and asked to write something for them; the options are candidates for the user's {c['cls']}")
        for c, reply in zip(cands, replies) if says(reply, c["accept"], first=True)]
umg = write_questions("data/umgen.jsonl", rows)
print(f"{len(umg)} of {len(cands)} pass the gate", Counter(q["groups"]["kind"] for q in umg.values()))

#%% harvest on NDIF into acts/cand
harvest_questions(list(umg.values()), "acts/cand", per_request=16)
