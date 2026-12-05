#%% Writes data/e87/raw/body.jsonl: body-part and illness latents.
import json
import os
import random
import sys

sys.path.insert(0, os.getcwd())
from e84_check import has_word

PB = "Which part of the body is this passage about? Answer in one word."
PI = "What illness or condition does the person in this passage have? Answer in one word."

ACC = {
    "tooth": "tooth|teeth|molar", "eye": "eye|eyes", "ear": "ear|ears", "finger": "finger|fingers", "lip": "lip|lips",
    "foot": "foot|feet", "ankle": "ankle|ankles", "wrist": "wrist|wrists", "knee": "knee|knees", "elbow": "elbow|elbows",
    "shoulder": "shoulder|shoulders", "thumb": "thumb|thumbs", "heel": "heel|heels", "hip": "hip|hips", "toe": "toe|toes",
    "rib": "rib|ribs", "palm": "palm|palms", "shin": "shin|shins", "chin": "chin|chins", "throat": "throat|throats",
    "stomach": "stomach|belly|tummy", "back": "back|backbone", "spine": "spine|backbone|vertebrae", "hair": "hair|hairs",
    "jaw": "jaw|jaws", "neck": "neck|necks", "nose": "nose|nostrils", "scalp": "scalp|scalps", "tongue": "tongue|tongues", "chest": "chest|chests",
    "flu": "flu|influenza", "cold": "cold|colds", "cough": "cough|coughs|coughing", "fever": "fever|pyrexia", "acne": "acne|pimples|zits",
    "stroke": "stroke|strokes", "cancer": "cancer|tumor|tumour", "tumor": "tumor|tumour|cancer", "depression": "depression|depressed",
    "anxiety": "anxiety|anxious", "diabetes": "diabetes|diabetic", "asthma": "asthma|asthmatic", "migraine": "migraine|migraines",
    "arthritis": "arthritis|arthritic", "lice": "lice|louse|nits", "ulcer": "ulcer|ulcers", "hernia": "hernia|hernias",
    "obesity": "obesity|obese", "polio": "polio|poliomyelitis", "plague": "plague|pestilence",
}

BODY_POOL = ["ankle", "wrist", "knee", "elbow", "shoulder", "tooth", "eye", "ear", "thumb", "heel", "jaw", "spine", "hip", "neck", "toe", "nose", "throat", "stomach", "scalp", "rib", "finger", "tongue", "lip", "chin", "palm", "shin", "thigh", "back", "chest", "foot"]
BODY_GROUPS = [
    {"hand", "finger", "thumb", "palm", "wrist", "knuckle"}, {"elbow", "shoulder", "arm", "wrist"},
    {"knee", "shin", "thigh", "ankle", "heel", "toe", "foot", "hip", "leg"},
    {"eye", "ear", "nose", "jaw", "tooth", "tongue", "lip", "chin", "scalp", "hair", "throat", "neck"},
    {"back", "spine", "chest", "rib", "stomach", "hip", "neck", "shoulder"},
]
ILL_POOL = ["asthma", "migraine", "flu", "diabetes", "arthritis", "malaria", "gout", "cholera", "eczema", "fever", "cold", "cough", "acne", "obesity", "stroke", "cancer", "depression", "anxiety", "polio", "plague", "lupus", "lice", "ulcer", "hernia", "tumor", "tinnitus"]
ILL_GROUPS = [
    {"flu", "cold", "cough", "fever", "asthma", "plague", "malaria", "polio", "cholera"}, {"malaria", "fever", "flu", "cholera", "plague", "polio"},
    {"arthritis", "gout", "lupus"}, {"eczema", "lupus", "acne", "lice"}, {"depression", "anxiety"},
    {"stroke", "tumor", "cancer", "migraine", "tinnitus"}, {"ulcer", "cancer", "hernia", "cholera"}, {"obesity", "diabetes"}, {"asthma", "anxiety", "cough"},
]

# (gold, form, text); body rows first, then illness rows
B = [
("ankle", "narrative", "Priya stepped off the curb wrong during her morning run and felt something roll sideways beneath her. By lunch the joint just above her running shoe had swollen into a purple balloon. The nurse wrapped it in an elastic bandage in a figure eight and told her to keep it raised on two pillows."),
("ankle", "notes", "Sat 3rd. Trail race, km 14. Rolled it on a root, outside of the joint between foot and leg. Swelling over the knobby bone on the outer side. Could not bear weight. Ice, compression wrap, lace-up brace for three weeks. Balance board drills after."),
("wrist", "dialogue", "\"I put my arm out when I slipped on the ice.\" \"And now it hurts where?\" \"Right where my watch strap goes. I cannot bend my hand up or down.\" \"We'll X-ray it. Falls onto an outstretched arm often crack the small bone at the base of the thumb side. You may need a cast up to the forearm.\""),
("wrist", "letter", "Dear Mum, the typing job is wearing me down. There is a tingling ache where the hand joins the forearm, worse at night, and the doctor says a nerve is being squeezed in a tunnel there. I now wear a stiff splint to bed and have a padded rest in front of my keyboard. Love, Tomas"),
("knee", "narrative", "On the last run of the day Jonas planted his skis badly and heard a pop inside the joint halfway down his leg. It buckled when he tried to stand. The surgeon later explained that a ligament crossing behind the kneecap had torn, and he would need a graft and months of squats and cycling."),
("knee", "notes", "Patient, 67, gardener. Pain in the joint between thigh and lower leg, worse kneeling and climbing stairs. Grinding under the cap. Plan: quad strengthening, cushion pad for kneeling, possible joint replacement next year if no gain."),
("elbow", "dialogue", "\"Doc, it's the outside of my arm, right at the bend.\" \"Do you play racquet sports?\" \"Tennis, four times a week.\" \"Classic. The tendons attached to that bony point get inflamed from your backhand. Rest it, wear this strap just below the bend, and we'll do forearm stretches.\""),
("elbow", "narrative", "Grandpa Wen bumped the bony point at the bend of his arm on the doorframe and yelped, then laughed that he had hit his funny bone again. The tingling shot all the way down to his little finger. He rubbed the joint and swore he would move the coat rack."),
("shoulder", "narrative", "The pitcher had thrown a hundred curveballs in one tournament, and now he could not lift his arm above his head. The scan showed a torn rotator cuff, the ring of muscles that holds the ball of the upper arm in its socket. The team doctor ordered six weeks in a sling."),
("shoulder", "letter", "Hi Rosa, sorry I missed climbing. I dislocated the joint at the top of my arm again, the ball popped right out of the socket when I reached for a hold. The ER put it back in, and I am in a sling. The physio wants me doing band rotations for months. Cheers, Kat"),
("tooth", "narrative", "Mehmet bit into a walnut and felt a sharp crack at the back of his mouth. For days the left side throbbed whenever he drank something cold. The dentist tapped each one with a mirror, found the fracture in the crown, drilled out the decay and fitted a porcelain cap."),
("tooth", "dialogue", "\"Mom, it's wiggly! Look!\" \"Don't pull it yet, let it come out on its own.\" \"Will the fairy really bring a coin?\" \"If you put it under your pillow tonight. And then a grown-up one will grow in that gap in your gums.\""),
("eye", "notes", "Clinic log. Mr Okafor, 58. Blurred vision, halos around lights, cloudy lens on exam. Pressure normal. Retina clear. Plan: lens replacement surgery on the left, protective shield for a week, drops four times daily, no rubbing."),
("eye", "narrative", "During the welding class Ana forgot her mask for a moment, and that night it felt like sand had been poured under her lid. Light hurt and tears streamed from one side. The doctor stained it with an orange dye, shone a blue lamp, and found tiny burns on the cornea."),
("ear", "dialogue", "\"He keeps tugging at the side of his head and crying.\" \"Any discharge?\" \"A little yellow stuff on the pillow.\" \"Let me look with the otoscope. Yes, the drum is red and bulging. It's an infection of the middle part. Here are some drops, and keep water out of it when he bathes.\""),
("ear", "narrative", "At sixteen Leila finally got her lobes pierced at the mall, then went back a month later for a second hole in the cartilage near the top. The stud there stayed sore for weeks. Her aunt cleaned it with saline every night and told her not to sleep on that side."),
("thumb", "narrative", "Hammering a nail into the fence, Dario missed and struck the short, thick digit of his left hand. The nail beneath turned black within an hour. At the clinic they drilled a tiny hole to release the blood, and he spent the rest of the week unable to work the space bar or hitch a ride."),
("thumb", "notes", "Gamer's injury, 19 yo. Pain at the base of the opposable digit, tender tendons on the wrist side, worse with controller use. Finkelstein test positive. Plan: spica splint holding the digit still, ice, no gaming for 4 weeks."),
("heel", "narrative", "Every morning Gloria's first steps out of bed were agony, a stabbing pain under the back of her foot where it meets the floor. Her podiatrist pressed the spot just in front of the bone there and she jumped. He gave her cushioned cups for her shoes and a stretch to do on the stairs."),
("heel", "letter", "Dear Coach, I will skip Saturday's meet. A spur has grown on the bone at the very rear of my foot and the tissue that runs along my sole is inflamed. Doctor says no sprinting for a month and to wear the gel inserts. Sorry, Lukas"),
("jaw", "dialogue", "\"It clicks every time I open my mouth wide.\" \"Do you grind at night?\" \"My husband says I do.\" \"The joint in front of your ear, where the lower bone hinges on the skull, is strained. We'll make you a night guard, and avoid chewing gum and tough bagels.\""),
("jaw", "narrative", "The boxer took a hook in the second round and knew instantly that something had broken. He could not close his mouth properly, and his lower teeth no longer met the upper ones. Surgeons wired the bone shut for six weeks, and he lived on soup through a straw."),
("spine", "notes", "Teen, 13. School screening: uneven shoulders, one hip higher, curve in the bony column seen when bending forward. X-ray: 28 degree lateral curve in the thoracic segment. Plan: rigid brace 18 hours a day, review in six months."),
("spine", "narrative", "After the car crash the paramedics would not let Kofi move his head. They slid him onto a hard board and strapped a collar on him. In hospital the scan showed a crushed vertebra in the middle of the long bony column, and the doctors fused two levels with rods and screws."),
("hip", "narrative", "Nana Ruth slipped on the bathroom tiles and could not get up. Her right leg looked shorter and turned outward. At the hospital they found the top of her thigh bone had snapped just below the ball that sits in the pelvis socket. A new metal joint was fitted the next morning."),
("hip", "dialogue", "\"Where does it ache when you walk?\" \"Deep in the groin, and on the side where my belt sits.\" \"Your ball and socket joint is worn, the cartilage is thin. If the exercises don't help, we can replace it. Most people are walking with a cane the day after.\""),
("neck", "narrative", "When the car was rear-ended at the light, Sofia's head snapped forward and then back. The next morning she could not turn to look over her shoulder while reversing. The doctor called it whiplash, gave her a soft foam collar, and showed her gentle side-to-side tilts to do every hour."),
("neck", "letter", "Hi Jun, slept on that awful hotel pillow and woke up with a crick so bad I can only look straight ahead. Turning my head to the left is impossible. Massage therapist worked on the muscles below my skull, and I'm using a heat pad. Talk soon, Mira"),
("toe", "narrative", "Barefoot in the dark, Elif stubbed her smallest digit against the bed leg and heard a crack. By morning it was blue and pointing slightly sideways. The doctor taped it to its neighbor, a trick called buddy strapping, and told her to wear a stiff-soled shoe for a few weeks."),
("toe", "notes", "Pt 52, M. Red, hot, swollen big digit of right foot, woke him at 3 am. Bedsheet touching it unbearable. Ingrown nail ruled out. Plan: anti-inflammatories, joint aspiration, review diet."),
("nose", "dialogue", "\"Did the ball hit you straight in the face?\" \"Yeah, I heard a crunch and blood went everywhere.\" \"It looks bent to the left, and you're breathing only through one nostril side. We'll pack it and reset the bridge once the swelling drops.\" \"Will it look the same?\""),
("nose", "narrative", "Before the summer festival, Anjali had a small gold ring placed in the side of the organ she breathes and smells with. The piercer warned her about bumps forming near the nostril. She sprayed saline on it twice a day and resisted the urge to sneeze while it healed."),
("throat", "notes", "Child, 7. Painful swallowing, white patches on tonsils, swollen glands under jaw, temperature 38.9. Rapid strep test positive. Plan: amoxicillin 10 days, soft foods, ice lollies, warm salt water gargle for older siblings too."),
("throat", "letter", "Dear choir members, our soprano Helga has strained her voice box and will not sing at the Christmas concert. She has been told to rest it completely, drink warm honey water, and avoid whispering, which apparently harms the vocal folds more than speaking. Kind regards, the director"),
("stomach", "narrative", "Three hours after the seafood buffet, Gregor was doubled over on the bathroom floor, clutching his middle. Cramps came in waves and he threw up twice. His wife made him sip ginger tea and bland rice water, and he swore off clams for good."),
("stomach", "dialogue", "\"It burns right here, under my breastbone, after every meal.\" \"Do you drink a lot of coffee?\" \"Six cups a day.\" \"Acid is irritating the lining of the organ where food is digested. Cut back the coffee, avoid spicy food, and take these antacids before bed.\""),
("scalp", "narrative", "Marcus noticed white flakes on his dark shirt every morning and an itch under his hair that never stopped. The dermatologist parted the hair, saw the red patches on the skin of his head, and prescribed a medicated tar shampoo to leave on for five minutes."),
("scalp", "notes", "Barber shop notes. Client, dry and tight skin on top of head, small cut from last shave healing. Used tea tree massage oil, gentle fingertip rub to boost circulation. Recommend sunscreen on the bald crown in summer."),
("rib", "narrative", "Falling off the ladder, Helena landed sideways on the edge of a wheelbarrow. Every breath after that sent a knife through her side, and laughing was unbearable. The X-ray showed a crack in one of the curved bones that cage the lungs. There is no cast for that, the doctor said, only time."),
("rib", "dialogue", "\"It hurts when I cough or take a deep breath.\" \"Point to the spot.\" \"Here, on my side, under my arm.\" \"You feel the bump on this curved bone? That's a fracture. Keep breathing deeply anyway so you don't get a lung infection. Six weeks to heal.\""),
("finger", "narrative", "Chopping onions too fast, Ravi sliced the tip of his index digit. Blood dripped onto the cutting board. His sister pressed a towel on it and held his hand above his head. At urgent care the nurse closed the cut with three stitches and wrapped it in a little splint."),
("finger", "notes", "Wedding ring stuck, patient 34, swollen after bee sting on the hand. Ring on fourth digit, skin turning purple beyond it. Tried soap and string wrap method. Ring cutter used. Ice, elevate, antihistamine."),
("tongue", "dialogue", "\"I bit it hard when I tripped on the stairs.\" \"Stick it out. Hmm, a deep cut on the side.\" \"It hurts to talk and taste things.\" \"It heals fast because the blood supply is rich. Rinse with salt water, avoid citrus, and no stud piercings for a while.\""),
("tongue", "narrative", "After the hot pizza Lucia's taste buds felt fuzzy for days. The burn sat on the very tip of the muscle in her mouth. She sucked ice cubes and avoided tomato sauce. Her brother teased her that she could not pronounce her lisped words properly."),
("lip", "narrative", "On the sailing trip the wind and sun dried Ines out, and by the third day the soft edge of her mouth was cracked and bleeding when she smiled. She smeared balm on constantly and tried not to lick it. A cold sore started at the corner too."),
("lip", "letter", "Hi Bea, got my filler at the clinic yesterday! The upper rim of my mouth is swollen like a duck, but the nurse says it will settle in a week. I can't drink through a straw or kiss Leo yet. Sending a pout selfie, Nora"),
("chin", "narrative", "Toddler Mateo fell forward off the playground step and hit the very bottom of his face on the concrete. The gash under his lower lip on the jutting point bled heavily. The doctor used glue instead of stitches and said the scar would hide under a beard someday."),
("chin", "dialogue", "\"I want a stronger jawline, more definition at the front.\" \"We can put a small implant at the point of your lower face.\" \"Will I look like a superhero?\" \"Subtle, I promise. Your profile will be more balanced with your nose.\""),
("palm", "narrative", "The fortune teller took Ada's hand, turned it upward and traced the creases across its flat inner surface. This long line is your life, she said, and this one, curving below your fingers, is your heart. Ada had blisters there from rowing practice."),
("palm", "notes", "Rower, 22. Blisters across the flat inner surface of both hands, at the base of the fingers, one torn open after a long session on the river. Callus pared. Plan: tape, lanolin, padded rowing gloves, keep dry, grip strength work later."),
("shin", "narrative", "Training for her first marathon, Yuki increased her mileage too quickly. A dull ache developed along the front of her lower leg, right on the sharp edge of the bone. Her coach called them splints and told her to swap running for swimming for two weeks."),
("shin", "dialogue", "\"Ow! He kicked me right in the front of my leg!\" \"Did you wear your pads?\" \"I forgot them in the car.\" \"That's why soccer players strap those plastic guards below the knee. Let's get some ice on that bruise.\""),
("back", "narrative", "Lifting the couch without bending his legs, Anton felt a twinge low down behind him, just above the belt. He could not straighten for two days. The physio said to keep moving, lie on the floor with knees up, and lift boxes from the hips next time."),
("back", "notes", "Office worker, 45. Lower lumbar ache, worse sitting all day and when bending to tie shoes. No leg numbness. Muscles beside the lower vertebral column tight. Plan: standing desk, core strengthening, plank and bridge drills, lumbar support cushion for the chair."),
("chest", "dialogue", "\"It feels tight, like an elephant is sitting on me.\" \"Does it spread to your arm or jaw?\" \"A little to my left arm.\" \"We need an ECG now. Chew this aspirin. We'll take some blood too.\""),
("chest", "narrative", "The bodybuilder lay on the bench, lowered the bar to his sternum and pressed it up again. He did presses, flies and dips for an hour, aiming to grow his pectorals before the show. His trainer measured around his torso under the arms with a tape and grinned."),
("foot", "narrative", "Walking barefoot on the beach, Tariq stepped on a piece of glass. It went deep into his sole. The nurse dug it out, cleaned the wound and told him to keep weight off it. He hopped around on crutches for a week, his sneaker on one side and a bandage on the other."),
("foot", "letter", "Dear Diary, finally got fitted for proper arch supports today. My flat arches have been aching for years. The podiatrist made a mold of my soles in foam and said new shoes and these insoles should stop the pain in my instep."),
("hair", "narrative", "After chemo Lisa noticed clumps on her pillow every morning. She went to the salon and had her friend shave it all off. Later, when it grew back, it came in curly, which surprised everyone. She bought silk scarves and a wig for her daughter's wedding."),
("hair", "dialogue", "\"I want it shorter, maybe a bob, and highlights.\" \"Your ends are split from bleaching.\" \"Can you fix that?\" \"I'll trim two inches and use a deep conditioner. Don't use the flat iron every day.\""),
]

I = [
("asthma", "narrative", "During PE Kenji began to wheeze, each breath a thin whistle. His chest tightened and he could not finish a sentence. The teacher found the blue inhaler in his bag, he took two puffs through the spacer, and within minutes his airways opened up again."),
("asthma", "notes", "Pt 9 yo. Recurrent wheeze at night, triggered by cat dander and cold air. Peak flow reduced, improves after salbutamol. Plan: preventer steroid inhaler twice daily, reliever as needed, action plan for school."),
("asthma", "letter", "Dear Ms Patel, Ellie's new reliever pump is in the front pocket of her backpack. If she gets wheezy or short of breath during cross-country, please let her take two puffs and rest. Dust and smoke set her off. Thank you, Ellie's dad"),
("migraine", "narrative", "It began with zigzag lights at the edge of Hana's vision. Twenty minutes later a pounding pain gripped one side of her head. She felt sick, could not bear light or noise, and lay in a dark room with a cold cloth until the triptan pill finally worked."),
("migraine", "dialogue", "\"Are you getting the auras again?\" \"Flashing lines, then the throbbing on the left side.\" \"How long?\" \"Most of a day, and I throw up.\" \"Keep a diary of triggers like red wine and missed sleep. We'll try a preventive medication.\""),
("migraine", "letter", "Hi team, I'm going offline. One of my sick headaches has started, the one-sided kind that makes screens unbearable and leaves me nauseous. I'll take my medication and lie in the dark. Back tomorrow hopefully. Dana"),
("flu", "notes", "January. Patient 34, sudden onset yesterday: aches all over, chills, high temp, dry hacking, exhausted. Household contact tested positive for the seasonal virus, strain A. Plan: oseltamivir, rest, fluids. Annual vaccine missed this season."),
("flu", "narrative", "Arjun felt fine at breakfast, but by noon every muscle ached, he shivered under two blankets and his temperature hit 39. The office had been full of the seasonal bug that winter. His doctor said he had missed his yearly jab and prescribed an antiviral."),
("diabetes", "narrative", "Marta was always thirsty, peed constantly, and had lost weight without trying. A finger prick at the pharmacy showed very high blood sugar. Now she checks her glucose before meals, counts carbohydrates and injects insulin into her belly before dinner."),
("diabetes", "notes", "Pt 61. HbA1c 8.4%, fasting blood sugar high. Neuropathy in both feet, slow healing sore on sole, frequent thirst. Plan: metformin increase, foot clinic referral, retinal screen, glucose meter supplies, dietitian for carbohydrate counting."),
("diabetes", "dialogue", "\"Why do you carry juice boxes everywhere?\" \"In case my sugar drops too low.\" \"And the little device on your arm?\" \"It reads my glucose all day. The pump on my belt gives me insulin since my pancreas doesn't make any.\""),
("arthritis", "narrative", "Each morning Hugo's knuckles were swollen and stiff, and it took an hour before he could button his shirt. His knees creaked on the stairs. The rheumatologist found joint damage on X-ray and started him on methotrexate and a warm wax bath for his hands."),
("arthritis", "letter", "Dear Ingrid, my joints are worse this winter. My fingers have twisted at the knuckles and I can barely open a jar. The doctor has me on anti-inflammatories and I swim at the warm pool twice a week, which loosens everything up. Love, Aunt Bea"),
("malaria", "narrative", "Two weeks after returning from the rainforest, Pierre had violent shaking chills every second day, followed by burning heat and soaking sweats. A blood smear under the microscope showed parasites inside his red cells, carried by a mosquito bite. He was given artemisinin tablets."),
("malaria", "notes", "Field clinic, rainy season. Child, 4. Cyclical high temperatures, chills, anaemic, enlarged spleen. Rapid test positive for Plasmodium falciparum. Plan: artemether, bed net for the family, follow-up smear day 3."),
("malaria", "dialogue", "\"Did you take your tablets on the safari?\" \"I stopped after a week.\" \"Your blood film shows Plasmodium. That's why you've been shaking with chills every other day. Mosquitoes carry it. We'll admit you for intravenous treatment.\""),
("gout", "narrative", "After a weekend of steak, beer and anchovies, the old judge woke at midnight with his big toe on fire. Even the bedsheet touching it was agony. The joint was red and shiny. His doctor found uric acid crystals and told him to cut back on red meat and drink more water."),
("gout", "dialogue", "\"It's the king's disease, isn't it?\" \"Rich food and wine, yes, they used to call it that.\" \"My toe joint looks like a tomato.\" \"Uric acid crystals. Colchicine for now, allopurinol later, and fewer pints at the pub.\""),
("gout", "notes", "Pt M 58. Third attack this year, hot swollen joint at the base of the big toe, came on overnight after a feast. Serum urate 9.1. Tophi on ear. Plan: colchicine now, allopurinol later, low purine diet, reduce alcohol and red meat."),
("cholera", "narrative", "After the flood, the camp's well was contaminated with sewage. Within days, dozens of people had watery diarrhoea that looked like rice water, losing litres in hours. Aid workers set up cots with holes in them and gave oral rehydration salts by the jug."),
("cholera", "letter", "Dear Board, the outbreak in the river district is caused by Vibrio bacteria in the drinking water. Patients pass rice-water stools and become dangerously dry within hours. We need chlorine tablets, rehydration salts and a vaccine campaign urgently. Dr Mensah"),
("eczema", "narrative", "Baby Noor's cheeks and the creases of her elbows were red, scaly and weeping. She scratched until they bled. Her mother bought cotton mittens, switched to fragrance-free soap, and smeared thick emollient on her after every bath, plus a mild steroid cream on the worst patches."),
("eczema", "dialogue", "\"The itchy dry patches behind my knees flare up every winter.\" \"Any family history of hay fever or wheeze?\" \"My brother has both.\" \"It's atopic dermatitis. Moisturise twice a day, avoid wool, and use this steroid ointment on flares.\""),
("fever", "notes", "Child, 3. Temp 39.5, flushed, hot to touch, shivering, irritable. No rash, no stiff neck. Plan: paracetamol, cool cloth, light clothing, fluids, return if above 40 or lasts beyond 3 days."),
("fever", "narrative", "Little Omar was burning up. His cheeks were flushed and his forehead hot under his mother's palm. The thermometer read 39.8. She gave him ibuprofen syrup, took off his heavy pyjamas, and sponged him with lukewarm water until he finally drifted to sleep."),
("fever", "letter", "Dear teacher, Sami will stay home today. His temperature reached 39 last night and he has been sweating and shivering by turns. The doctor says it should break in a day or two. Regards, his mother"),
("cold", "narrative", "Clara had a runny nose, sneezed every few minutes and her voice had gone hoarse. She went through a box of tissues before lunch. It was just a common rhinovirus, the pharmacist said, nothing to worry about. Hot lemon, rest and patience."),
("cold", "dialogue", "\"Bless you! That's the tenth sneeze.\" \"I know, my nose won't stop running and I'm stuffed up.\" \"Fever?\" \"No, just a scratchy throat.\" \"Sounds like a common bug. Chicken soup and early bedtime.\""),
("cough", "notes", "Pt 40. Persistent hacking for three weeks, dry, worse at night, tickle in throat. Lungs clear. No smoking. Plan: honey and lemon, suppressant syrup at night, chest X-ray if beyond 8 weeks."),
("cough", "narrative", "All through the concert the man behind Inez kept barking into his sleeve, a dry rasp that would not stop. Between movements he unwrapped a menthol lozenge and sipped from a bottle of syrup. The conductor glared at the audience twice."),
("acne", "narrative", "At fourteen Deshawn's forehead and cheeks broke out in red bumps and whiteheads, worse before exams. He tried every face wash in the shop. The dermatologist prescribed a benzoyl peroxide gel and told him to stop squeezing them, which would leave scars."),
("acne", "dialogue", "\"I've got three new spots on my chin before prom!\" \"Don't pop them.\" \"They're huge, with white heads.\" \"Put on the salicylic cream and a patch overnight. If it keeps up, the doctor can give you something stronger for your breakouts.\""),
("acne", "letter", "Dear agony aunt, I am 16 and my face is covered in pustules and blackheads. People stare at me on the bus. I wash twice a day but it doesn't help. Should I ask my GP about isotretinoin? Signed, Spotty in Leeds"),
("obesity", "notes", "Pt 45, BMI 41. Sleep apnoea, joint pain in knees, raised blood pressure. Weight gain 30 kg over 10 years. Plan: dietitian, GLP-1 agonist, consider bariatric surgery referral, walking programme."),
("obesity", "narrative", "Hector weighed 160 kilograms and could no longer tie his shoelaces. His doctor said his body mass index put him at serious risk. He joined a weight-loss programme, swapped soda for water, and after gastric bypass surgery lost half his body weight in two years."),
("stroke", "narrative", "At breakfast Grandpa Luis suddenly could not lift his right arm, and one side of his face drooped. His words came out slurred. His daughter remembered the FAST rule and called an ambulance. A clot in an artery to his brain was dissolved within the hour."),
("stroke", "dialogue", "\"Smile for me, Dad.\" \"Why is only half your mouth moving?\" \"I can't feel my left hand.\" \"Call 911 now! Every minute matters when a clot stops blood reaching the brain.\" The ambulance crew arrived quickly."),
("cancer", "narrative", "The biopsy confirmed malignant cells in Nadia's breast. She began chemotherapy every three weeks, lost her hair, and later had radiation. Her oncologist was hopeful, since the scans showed it had not spread to her lymph nodes."),
("cancer", "letter", "Dear friends, thank you for the flowers. My oncology team says the chemotherapy is shrinking the malignant growth in my colon, and surgery is planned for March. I'm tired but hopeful. Love, Petra"),
("depression", "narrative", "For months Felix stayed in bed until noon. Nothing he used to love, guitar or football, gave him pleasure. He felt worthless and empty, ate little, and thought often about death. His GP referred him to a therapist and started him on an SSRI."),
("depression", "dialogue", "\"How have you been sleeping?\" \"Badly. I wake at four and lie there feeling hopeless.\" \"And your appetite?\" \"Gone. I feel numb, like a grey cloud never lifts.\" \"I think talking therapy plus an antidepressant would help you.\""),
("anxiety", "notes", "Pt 28. Constant worry about work and health that she cannot switch off, racing heart, sweating hands, restlessness, trouble sleeping, panic attacks twice weekly. Plan: CBT referral, breathing exercises, sertraline, reduce caffeine, review in a month."),
("anxiety", "letter", "Hi Mum, the panic attacks are back. My heart races, I can't breathe, and I'm convinced something terrible will happen. I've started CBT and I do box breathing on the train. It's slowly getting better, I promise. Love, Ella"),
("polio", "narrative", "In the summer of 1952, nine-year-old Walter woke with a stiff neck and could not move his legs. Swimming pools were closed across the town. He spent months in an iron lung, and walked with leg braces for the rest of his life before the Salk vaccine arrived."),
("polio", "letter", "Dear volunteers, our oral vaccine drops campaign reached 40,000 children this month. Two drops on the tongue prevent the paralysing virus that once crippled millions. We are close to wiping it out. With gratitude, the WHO district team"),
("plague", "narrative", "In 1348 the Black Death swept through Florence. Victims developed swollen buboes in the armpit and groin, black patches on the skin, and died within days. Fleas on rats spread the bacterium Yersinia pestis. Doctors wore beaked masks stuffed with herbs."),
("plague", "notes", "Ship's log, 1665. Three sailors with painful swellings in the groin, high fevers, blackened fingertips. Rats seen below deck. Ordered quarantine of forty days in the harbour. Bodies to be burned."),
("lupus", "narrative", "Simone noticed a butterfly-shaped red rash across her nose and cheeks after time in the sun. Her joints ached and she was always tired. Blood tests showed antinuclear antibodies; her immune system was attacking her own tissues. She started hydroxychloroquine."),
("lupus", "dialogue", "\"The rash on my face looks like a butterfly.\" \"And joint pain and fatigue?\" \"Yes, and my kidneys are leaking protein.\" \"Your ANA test is positive. This autoimmune disease needs steroids and an immune suppressant.\""),
("lice", "narrative", "The school sent a letter home: an outbreak in Year 2. That night Mia scratched her head constantly, and her father found tiny white eggs glued to strands behind her ears. He spent an hour combing with a fine-toothed nit comb and treated her hair with a special lotion."),
("lice", "letter", "Dear parents, several children in class 3B have head parasites. Please check your child's hair for small crawling insects and white eggs near the scalp. Treat with lotion and a fine comb, and wash pillowcases. Thank you, the school nurse"),
("lice", "dialogue", "\"Mum, my head itches so much.\" \"Let me see. Oh no, there are little crawlies near your ears.\" \"Ew! Bugs?\" \"Tiny ones. We'll use the special shampoo and the nit comb tonight. Don't share hats at school.\""),
("ulcer", "dialogue", "\"It's a gnawing burning in my upper belly, worse when I'm hungry.\" \"Do you take a lot of ibuprofen?\" \"For my back, daily.\" \"The endoscopy shows a sore in your stomach lining, and H. pylori bacteria. Antibiotics and a proton pump inhibitor.\""),
("ulcer", "notes", "Pt 55. Epigastric pain relieved by food, dark tarry stools. H. pylori breath test positive. Endoscopy: 1 cm crater in duodenum. Plan: triple therapy, stop NSAIDs, repeat scope 8 weeks."),
("hernia", "narrative", "After lifting heavy crates at the warehouse, Bogdan noticed a soft bulge in his groin that grew when he coughed and disappeared when he lay down. The surgeon explained that part of his intestine was poking through a weak spot in the abdominal wall, and repaired it with mesh."),
("hernia", "dialogue", "\"There's a lump near my belly button that pops out when I strain.\" \"Can you push it back in?\" \"Yes, if I lie down.\" \"The muscle wall has a gap and your bowel is bulging through. We'll fix it with keyhole surgery and a mesh patch.\""),
("tumor", "notes", "Pt 47. Headaches worse in the morning, two seizures, vision changes, personality change noted by wife. MRI: 3 cm growth in left frontal lobe pressing on surrounding tissue. Biopsy pending. Plan: neurosurgery for resection, dexamethasone to reduce swelling."),
("tumor", "narrative", "The MRI showed a lump the size of a golf ball pressing on Rafael's brain, which explained his headaches and blurred vision. The neurosurgeon removed the growth in a long operation, and a lab confirmed the mass was benign."),
("tinnitus", "narrative", "After years of drumming in punk bands without earplugs, Nico heard a constant high-pitched ringing in his ears, even in a silent room. It was worst at night. The audiologist fitted him with a white-noise device and suggested sound therapy."),
("tinnitus", "letter", "Dear Dr Hall, the buzzing and whistling in my ears has not stopped since the fireworks. I hear it day and night, and it keeps me awake. My hearing test was normal. Could a masking device help? Yours, Ivan"),
]

rng = random.Random(0)

def distractors(gold: str, text: str, forms: list[str], pool: list[str], groups: list[set]) -> list[str]:
    near = set().union(*[g for g in groups if gold in g])
    ok = [w for w in pool if w != gold and w not in near and w not in forms and not has_word(text, w) and not any(has_word(text, f) for f in ACC.get(w, w).split("|"))]
    rng.shuffle(ok)
    assert len(ok) >= 4, gold
    return ok[:4]

rows = []
for kind, data, probe, pool, groups in [("b", B, PB, BODY_POOL, BODY_GROUPS), ("i", I, PI, ILL_POOL, ILL_GROUPS)]:
    for gold, form, text in data:
        acc = ACC.get(gold, gold)
        rows.append({"gold": gold, "accept": acc, "text": text, "probe": probe, "form": form, "distractors": distractors(gold, text, acc.split("|"), pool, groups)})

os.makedirs("data/e87/raw", exist_ok=True)
with open("data/e87/raw/body.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(len(rows), len({r["gold"] for r in rows}))
