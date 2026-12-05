# Writes data/e87/raw/vehicle.jsonl: texts whose hidden latent is the vehicle the main character travels in or on.
import json
import sys

sys.path.insert(0, "/home/ek/wgmn/looplens")
from e84_check import has_word

PROBE = "What is the main character travelling in or on? Answer in one word."
ACCEPT = {
    "train": "train|railway|rail|locomotive|railroad", "canoe": "canoe", "tram": "tram|streetcar|trolley|tramway", "taxi": "taxi|cab|taxicab",
    "ferry": "ferry|ferryboat", "helicopter": "helicopter|chopper|heli", "sled": "sled|sledge|dogsled", "bus": "bus|coach|minibus",
    "truck": "truck|lorry|semi|rig", "yacht": "yacht|sailboat", "raft": "raft", "kayak": "kayak", "plane": "plane|airplane|aeroplane|jet|aircraft|flight|airliner",
    "bike": "bike|bicycle|cycle", "car": "car|automobile|sedan", "ship": "ship|vessel|liner|freighter", "boat": "boat|rowboat|dinghy|skiff",
    "balloon": "balloon", "wagon": "wagon|covered", "cart": "cart|oxcart", "van": "van|minivan|campervan", "jeep": "jeep", "limousine": "limousine|limo",
    "ambulance": "ambulance", "rocket": "rocket|spacecraft|spaceship|capsule|shuttle", "camel": "camel|dromedary", "horse": "horse|pony|stallion|mare",
    "tank": "tank", "sleigh": "sleigh", "lift": "lift|elevator", "barge": "barge|narrowboat|houseboat", "donkey": "donkey|mule|burro|ass",
    "elephant": "elephant", "hearse": "hearse", "chariot": "chariot", "kart": "kart|gokart|go-kart|karting", "zeppelin": "zeppelin|airship|blimp|dirigible",
    "yak": "yak", "punt": "punt",
}
CAT = {}
for c, gs in {"land": "train tram taxi bus truck car van jeep limousine ambulance tank hearse kart lift", "water": "canoe ferry yacht raft kayak ship boat barge punt",
              "air": "helicopter plane balloon rocket zeppelin", "animal": "camel horse donkey elephant yak", "other": "sled sleigh bike wagon cart chariot"}.items():
    for g in gs.split(): CAT[g] = c
POOL = {"land": ["bus", "truck", "tram", "train"], "water": ["canoe", "ferry", "kayak", "yacht"], "air": ["helicopter", "balloon", "rocket", "plane"],
        "animal": ["camel", "elephant", "horse", "donkey"], "other": ["sled", "sleigh"]}

R = [
# train
("train", "narrative", "Mira pressed her forehead to the window as the carriage swayed over the points. A guard in a peaked cap punched her ticket, and the dining coach smelled of coffee. Telegraph poles flicked past, the wheels clacked over the sleepers in a steady rhythm, and a long whistle sounded as they plunged into a tunnel."),
("train", "notes", "Platform 4, 07:12 departure. Seat 38, forward-facing, coach F. Quiet carriage, no calls. Change at Crewe, connection six minutes, check the departure boards. Trolley service until Preston. Delay: signal failure near Warrington, sat on the tracks twenty minutes. Arrive Glasgow Central 11:40."),
("train", "letter", "Dear Gran, I am writing this in the sleeper berth somewhere past Vienna. The bunk is narrow, the attendant brought tea at six, and every station we roll through has its own clanging bell. The wheels click over the track joints all night, which I thought would keep me up, but it rocks you to sleep. Love, Tomas"),
# canoe
("canoe", "narrative", "Ellen knelt in the bow while her brother steered from the stern, both of them dipping single-bladed paddles in turn. The open hull of cedar strips rocked whenever she shifted her weight. At the portage they flipped it over their heads and carried it along the muddy trail to the next lake."),
("canoe", "dialogue", "\"Switch sides, my arm's dead.\" \"Okay, paddle on the left. J-stroke, remember, or we'll spin.\" \"There's water sloshing round my knees.\" \"Then stop rocking. Kneel lower. And when we reach the portage, you're carrying the front end over your head this time.\""),
("canoe", "notes", "Day 3, Boundary Waters. Two portages, 180 rods total. Yoke pad loose, retie. Gunwale scraped on granite at the second landing. Stern paddler: Dev. Wind on the nose after lunch, stayed tight to the shore. Camp on island site 14. Loons at dusk."),
# tram
("tram", "narrative", "The little bell clanged twice and the car glided down the middle of the boulevard on its steel tracks. Overhead the pantograph sparked against the wire. Ilse held a leather strap, watching shoppers step off at the stop by the cathedral while cyclists dodged the rails beside them."),
("tram", "dialogue", "\"Is this the number twelve?\" \"Yes, it runs on the tracks all the way to the harbour.\" \"Do I buy a ticket from the driver?\" \"No, validate it at the yellow machine by the door. Hold on, it lurches on the curve by the opera house, and mind the overhead wires sparking.\""),
("tram", "letter", "Hi Sam, Melbourne is lovely. Today I rode the free city circle loop in an old green wooden car that dings its bell at every corner. It runs right down the centre of the street on rails, under the overhead wires, and the conductor gave a little history talk between stops."),
# taxi
("taxi", "narrative", "Raj slid into the back seat and gave the driver the address of the hotel. The meter ticked over with a red glow as they crawled through Midtown, the driver honking and muttering into his radio. At the curb Raj tapped his card on the screen in the partition and added a tip."),
("taxi", "dialogue", "\"Where to, love?\" \"King's Cross, please, and quickly if you can.\" \"Traffic's murder on Euston Road. I'll go the back way.\" \"How much will that be?\" \"Meter's running, should be around twenty quid. You want a receipt with that?\""),
("taxi", "notes", "Flagged one outside the terminal, yellow with a light on the roof. Fare on the meter 34.50, plus tolls. Driver took the bridge, not the tunnel. Plastic partition, card reader in the back. Got a receipt for expenses. Hailing another tomorrow at 6 a.m."),
# ferry
("ferry", "narrative", "Cars rumbled up the steel ramp into the hold, and Nora climbed the stairs to the open deck. The horn blasted as the vessel pulled away from the pier, gulls trailing the wake. Forty minutes later the island's terminal came into view, and the loudspeaker told drivers to return to their vehicles."),
("ferry", "letter", "Dear Mum, We crossed to the island this morning. Drove the car onto the lower deck with a hundred others, then went up for a bacon roll in the lounge. The crossing took ninety minutes and the sea was rough, so half the passengers looked green. We docked at noon."),
("ferry", "notes", "Terminal check-in 08:30, lane 7. Vehicle deck closes 15 min before sailing. Passenger lounge deck 5. Crossing time 2h 15m. Return sailing 18:00 from the island port. Bring motion sickness tablets. Foot passengers board via the gangway."),
# helicopter
("helicopter", "narrative", "The rotors began to turn, slowly at first, then a thudding roar that shook the whole cabin. Kai pulled on the headset, and the pilot lifted them straight up off the hospital roof pad. They hovered for a moment, tilted forward and swept low over the valley toward the stranded hikers."),
("helicopter", "dialogue", "\"Keep your head down when you approach, the blades are still spinning.\" \"Can we land right on the glacier?\" \"Yes, we'll hover first and set down on the skids.\" \"It's so loud.\" \"Put the headset on and you'll hear me over the rotor noise.\""),
("helicopter", "notes", "Scenic tour, 25 min, Kauai. Weight check before boarding. Front seat next to pilot. Doors off, harness on. Hovered beside the waterfall in the crater. Rotor wash flattened the grass on the pad at landing. Headsets with music."),
# sled
("sled", "narrative", "The huskies yelped and lunged against the gangline until Aput lifted the snow hook. Then they were off, the runners hissing over the crust, and he rode the back with one boot braking on the drag mat. Twelve dogs pulled him across the frozen lake toward the next checkpoint."),
("sled", "letter", "Dear Ollie, Today we tried mushing! I stood on the runners at the back while eight dogs pulled us through the pine forest. The guide showed me how to brake and shout 'gee' and 'haw' to turn the lead dog. I fell off twice into the snow. Love, Harriet"),
("sled", "notes", "Iditarod leg, Rainy Pass. Dogs: 14 in harness, dropped Juneau with a sore wrist. Runner plastic worn, replace at checkpoint. Snow hook bent. Brake bar sticking. Temperature minus 31. Bootie count low. Mushed 9 hours, rested 4."),
# bus
("bus", "narrative", "Lena tapped her pass on the reader beside the driver and climbed to the upper deck. At each stop the doors hissed open and a recorded voice announced the next street. When she saw the library approaching, she pressed the red button on the pole, and a bell dinged at the front."),
("bus", "dialogue", "\"Does this one go past the hospital?\" \"Route 47, yeah, it's six stops.\" \"Can I pay with cash?\" \"Exact change only, the driver doesn't give change.\" \"How will I know when to get off?\" \"Pull the cord when you see the big roundabout.\""),
("bus", "notes", "Overnight Greyhound, Denver to Salt Lake. Seat 12 window. Driver change at Grand Junction. Restroom at the back, smelled bad. Rest stop 2 a.m., 15 minutes. Luggage under the vehicle, tag 4471. Arrived terminal 40 min late."),
# truck
("truck", "narrative", "Dale climbed up into the cab of his eighteen-wheeler, logged his hours, and pulled out of the depot with forty tonnes of frozen chicken in the trailer behind. He shifted through the gears on the long grade, talked to other drivers on the CB radio and stopped at a weigh station near Amarillo."),
("truck", "letter", "Hey Jenny, I'm parked at a diesel stop in Nebraska, sleeping in the bunk behind the seats again. The load is steel pipe for a job in Omaha. Engine brakes kept everyone up at the fuel island. Should be home Friday after I drop the trailer. Love, Dad"),
("truck", "notes", "Logbook. Load: 22 pallets, reefer set at 34F. Trailer 5301. Weigh station I-80 passed. Air brake check done. Fuel diesel 140 gallons. Mandated 10-hour break at the Flying J. Dock appointment 06:00 Joliet."),
# yacht
("yacht", "narrative", "Beatrix lounged on the teak foredeck while the crew trimmed the mainsail. Below, the saloon had leather sofas and a chef plating lobster in the galley. They anchored in a turquoise cove off Mykonos, and a steward brought champagne before she dove off the swim platform at the stern."),
("yacht", "dialogue", "\"Coming about! Watch the boom!\" \"Should I ease the jib sheet?\" \"Yes, now winch it in on the other side.\" \"The captain says we'll moor in the marina at Antibes tonight.\" \"Good, the crew can hose down the deck and we'll eat in the cockpit.\""),
("yacht", "letter", "Dear Clara, This charter is unreal. Sixty feet, three cabins, a captain and a chef, and we sail between the Greek islands every morning. Last night we moored stern-to in a harbour full of millionaires. I am sunburnt on the flybridge as I write. Kisses, Ava"),
# raft
("raft", "narrative", "The guide yelled 'forward two!' and all six of them dug their paddles into the churning water. The inflatable bucked over the rapid, bouncing off a boulder, and Tom was nearly flung out before grabbing the perimeter line. They spun into an eddy, soaked and laughing, helmets dripping."),
("raft", "notes", "Grand Canyon, day 4. Rapids: Hance (class 7 on canyon scale), Sockdolager. Inflatable tubes pumped at dawn. Six paddlers plus guide at the oars. Lost one sandal. Flipped nobody. High-sided once on a rock. Camp on sandbar mile 87."),
("raft", "letter", "Dear Pa, We lashed six logs together with rope and floated down the river like Huck Finn. We made a little shelter of branches in the middle and steered with a long pole. At night we tied up to a willow and fished off the edge. Your son, Jem"),
# kayak
("kayak", "narrative", "Sora snapped the spray skirt over the cockpit rim and pushed off from the beach. She sat low, legs braced against the foot pegs, swinging the double-bladed paddle left, right, left. Sea lions surfaced beside her hull. When a wave rolled her over, she hip-snapped back upright."),
("kayak", "dialogue", "\"Is the spray skirt tight?\" \"I think so. It's cramped in here.\" \"Keep your knees against the deck and rotate your torso with each stroke.\" \"What if I tip over?\" \"Pull the grab loop on the skirt and wet-exit, or try the roll I showed you.\""),
("kayak", "notes", "Sea trip, Johnstone Strait. Single cockpit, rudder pedals. Dry bags in fore and aft hatches. Double paddle, feathered 45 degrees. Practised Eskimo roll in the bay. Orcas at 2 p.m. Spray skirt leaking at the waist."),
# plane
("plane", "narrative", "Grace fastened her seatbelt as the cabin crew went through the safety demonstration. The engines roared, the runway blurred, and then the ground fell away. At cruising altitude the captain announced the weather in Lisbon, and a cart rattled down the aisle with drinks and tiny pretzels."),
("plane", "dialogue", "\"Window or aisle?\" \"Window, I like watching the takeoff.\" \"Put your tray table up, we're about to taxi to the runway.\" \"My ears are popping.\" \"Chew gum. The captain said we'll land at Heathrow in about seven hours.\""),
("plane", "notes", "Boarding pass: Gate B22, seat 31A, group 4. Overhead bins full. Turbulence over the Atlantic, seatbelt sign on 40 min. Meal: chicken or pasta. Landed 25 min early, taxied 15 min to the gate. Very tired."),
("plane", "letter", "Dear Kenji, I'm writing on a napkin at 35,000 feet. The engines are humming and the cabin lights are dimmed. Below the wing the clouds look like snowfields. The steward in the aisle just brought tea. We touch down in Tokyo in four hours. Love, Mei"),
# bike
("bike", "narrative", "Ana clicked her shoes into the pedals and stood on them to climb the hill. The chain rattled as she shifted to a lower gear. At the top she coasted down, wind in her face, squeezing the brakes on the handlebars before the corner, her tyres humming on the smooth tarmac."),
("bike", "dialogue", "\"Your chain's come off again.\" \"Ugh, my hands are covered in grease.\" \"Shift into the small cog and walk it back on.\" \"And the front tyre's soft.\" \"I've got a pump on my frame. Then let's pedal to the cafe, it's downhill most of the way.\""),
("bike", "notes", "Commute log. 14 km, 38 min. Headwind on the canal path. Pedalled through the red light, bad. Back brake pads worn. Tyre pressure 80 psi. Saddle raised 1 cm, knee better. Locked to the rack outside work."),
# car
("car", "narrative", "Owen buckled up, adjusted the rear-view mirror and turned the key. He merged onto the motorway, set cruise control and fiddled with the radio. When the fuel light came on, he pulled into a petrol station, filled up, and grabbed a coffee before getting back behind the wheel."),
("car", "dialogue", "\"Are we there yet?\" \"Two more hours. Buckle up back there.\" \"Can we stop at the services? I need a wee.\" \"After the next junction. Hand me the sunglasses from the glovebox.\" \"Can I sit in the front seat?\" \"When you're older.\""),
("car", "letter", "Dear Hana, The road trip is going well. I drove the whole coast road today with the windows down and the radio loud. The hatchback overheated near Big Sur, so we waited at a lay-by. Tomorrow I park it at the motel and we hike. Love, Liv"),
# ship
("ship", "narrative", "From the promenade deck, Arthur watched the tugboats nudge the great four-funnelled hull out of Southampton. Smoke poured from the stacks. That night he dined in the first-class saloon under crystal chandeliers, and the steward told him they would reach New York in six days if the North Atlantic stayed calm."),
("ship", "letter", "Dearest Elsie, We have been at sea eleven days. My cabin is below the waterline in steerage, and the engines throb through the hull all night. On deck the emigrants sing in a dozen languages. The purser says we sight Ellis Island on Thursday. Your loving brother, Piotr"),
("ship", "notes", "Container carrier log. Bridge watch 0000-0400. Heading 274, 18 knots. Containers on deck: 4,200 TEU. Engine room reports normal. Pilot boards at the harbour mouth. Crew of 22. Lifeboat drill Sunday."),
# boat
("boat", "narrative", "Grandpa pulled the cord on the little outboard motor and it sputtered to life. Finn sat on the middle bench in his life jacket, holding the fishing rods, while the aluminium hull slapped against the waves. They putted out to the reed beds, cut the engine and dropped the anchor over the side."),
("boat", "dialogue", "\"Pull on the oars together, or we'll go in circles.\" \"My oarlock keeps slipping.\" \"Push it down. Now row toward the dock.\" \"There's water in the bottom.\" \"Grab the bailer under the bench and scoop it out. Mind you don't stand up and rock us.\""),
("boat", "notes", "Lake day. Rowing out to the island: 25 min. Wooden hull leaks a bit, bail every half hour. Oarlocks squeak, grease them. Tied up at the jetty with a bowline. Caught 3 perch. Life jackets in the locker under the seat."),
# balloon
("balloon", "narrative", "At dawn the crew inflated the huge envelope with fans, then the pilot fired the burner and it rose upright. Priya climbed into the wicker basket. With a roar of flame they drifted silently over Cappadocia's fairy chimneys, the only sound the occasional burst of the gas burner above her head."),
("balloon", "letter", "Dear Theo, I finally did it! We floated over the Loire valley in a wicker basket under a striped envelope. There is no wind up there because you move with it. The pilot pulled a cord to blast the burner. We landed in a field and drank champagne. Love, Isla"),
("balloon", "notes", "Flight 06:15, launch field near Albuquerque. Envelope inflated 20 min. Basket holds 8. Burner blasts every few minutes. Max altitude 3,000 ft. Drifted 11 miles with the wind. Chase vehicle followed. Landing bumpy, tipped onto its side."),
# wagon
("wagon", "narrative", "The oxen strained as the train of settlers forded the Platte. Martha sat on the wooden bench up front, under the stretched canvas bonnet, while the iron-rimmed wheels groaned over the stones. At sunset the families drew into a circle on the prairie and lit their cooking fires."),
("wagon", "letter", "Dear Sister, We have travelled two months along the Oregon Trail. Everything we own is packed beneath the canvas cover, and Pa drives the team of oxen from the seat. A wheel broke near Fort Laramie and took a day to mend. Your loving Abigail"),
("wagon", "notes", "Trail journal, June 14. 14 miles today. Crossed the Sweetwater. Axle grease low. Canvas top torn by wind, patched. Oxen tired, one lame. Circled up with nine other families. Children walk beside the wheels."),
# cart
("cart", "narrative", "The farmer clicked his tongue and the old ox plodded forward, pulling the two-wheeled vehicle down the dusty lane. Ravi sat on sacks of rice in the open wooden bed, bouncing with every rut, his legs dangling off the back as the village market came slowly into view."),
("cart", "dialogue", "\"Can I ride in the back with the hay?\" \"If you hold on. The wheels jolt on the cobbles.\" \"Why's the ox so slow?\" \"Because he's old, like me. Sit still, we'll be at the market by noon.\" \"Can I hold the switch?\""),
("cart", "notes", "Village fair. Rode the two-wheeled pony trap from the farm: 3 miles. Wooden seat, no springs, sore. Wheel rim squeaks. Unloaded the vegetable crates at the square. Return trip with an empty bed, faster."),
# van
("van", "narrative", "The four of them crammed their amps and drum kit into the back, slid the side door shut and set off for the gig in Leeds. Josh sat in the middle of the front bench, between the driver and the bassist, with a guitar case wedged against his knees for three hours."),
("van", "letter", "Hi Luca, We're living in our converted camper now! There's a fold-out bed in the back, a tiny stove, and a sliding side door that opens onto the beach. We park up in a different cove every night. Fuel costs a fortune though. Love, Rosa and Jack"),
("van", "dialogue", "\"Is the delivery for number nine?\" \"Yes, open the back doors, it's the big box.\" \"Can I ride with you to the next drop?\" \"Hop in the passenger seat. Mind the parcels on the floor.\" \"How many stops today?\" \"A hundred and twenty.\""),
# jeep
("jeep", "narrative", "On safari, Amara stood up through the open roof of the boxy four-by-four as the guide bounced it over the rutted track. A pride of lions lay in the shade. The canvas top was rolled back, the windscreen folded down, and dust coated every seat by noon."),
("jeep", "notes", "Wrangler rental, Moab. Doors off, soft top down. 4WD low on the slickrock trail. Spare tyre on the back. Got stuck in sand at Hell's Revenge, aired down the tyres. Wiped red dust off the dash."),
("jeep", "dialogue", "\"Sergeant, take the open-top one to the forward post.\" \"Yes, sir. Shall I put the windscreen down?\" \"Yes, and mount the radio in the back.\" \"The road's all mud.\" \"Four-wheel drive will handle it. It got us through Normandy, it'll get you there.\""),
# limousine
("limousine", "narrative", "The chauffeur opened the rear door and Bianca stepped into the long stretched cabin, all leather sofas and blue LED lights. A minibar held chilled champagne. The privacy screen slid up between them and the driver as they glided toward the red carpet, fans peering at the tinted windows."),
("limousine", "dialogue", "\"There are twelve of us, will we all fit?\" \"It's the stretch model, plenty of room.\" \"Is there a bar?\" \"Champagne in the cooler, and the driver will raise the privacy partition.\" \"This is the best prom ever.\" \"Smile for the photos at the door.\""),
("limousine", "letter", "Dear Aunt Rose, For our wedding the hotel sent a long white stretch with a uniformed chauffeur. We sat on the leather couch in the back, sipping bubbly and waving through the tinted windows. It felt like being a film star for a day. Love, Jess"),
# ambulance
("ambulance", "narrative", "Strapped to the stretcher, Ivan felt every bump as the siren wailed overhead. A paramedic checked his oxygen mask and pressed his chest with a stethoscope. Blue lights flickered through the rear windows. 'Two minutes to A and E,' the driver called back, swerving through the red light."),
("ambulance", "dialogue", "\"Can you tell me your name?\" \"Marta. Where am I?\" \"You're in the back with me, I'm a paramedic. We're on the way to St Thomas's.\" \"Why's it so loud?\" \"That's the siren, love. Keep the mask on.\""),
("ambulance", "notes", "Crew notes. Patient: male, 64, chest pain, on the stretcher in the back. Lights and sirens. ECG in transit. Oxygen 15 L. Stretcher secured. ETA hospital 6 min. Handover to the emergency department nurse 14:32."),
# rocket
("rocket", "narrative", "Strapped into her couch at the top of the stack, Commander Ortiz heard the countdown reach zero. The engines ignited with a thunder that rattled her teeth, and the g-forces crushed her into the seat. Stage separation came with a jolt, and then the sky outside the porthole turned black."),
("rocket", "notes", "Mission log, T-minus 10 min. Crew hatch sealed. Fuel tanks pressurised, LOX loaded. Launch pad 39A. Liftoff 09:32. Max Q at 70 s. Booster separation at 2:30. Orbit insertion 8:40. Weightless."),
("rocket", "dialogue", "\"Houston, we have liftoff.\" \"Roger, you are clear of the tower.\" \"The shaking is intense.\" \"Expected, first stage burn. Stand by for staging.\" \"Staging confirmed, second stage ignition.\" \"Copy that, you're on your way to orbit.\""),
# camel
("camel", "narrative", "The beast knelt, groaning, and Yusuf climbed onto the saddle behind its hump. It rose back legs first, tipping him forward, then front legs. All day they swayed across the Sahara dunes in a caravan, the animal chewing its cud and spitting, plodding on without water."),
("camel", "letter", "Dear Dad, I rode a one-humped beast into the desert near Merzouga! Getting up is the scary part, it lurches forward when it stands. The saddle sits on the hump and you sway like a ship. We camped in Berber tents among the dunes. Love, Noor"),
("camel", "notes", "Wadi Rum trek, 3 days. Mount: 'Saffron', female, grumpy, spits. Saddle sore. Kneels to let you on. Covered 18 km over sand. Drinks a huge amount at the well. Caravan of six animals."),
# horse
("horse", "narrative", "Clara slid her boots into the stirrups and gathered the reins. Her mount snorted and pawed the ground. She squeezed with her heels and they broke into a trot, then a gallop across the meadow, its mane whipping her face and its hooves drumming on the turf."),
("horse", "dialogue", "\"Heels down, back straight.\" \"She keeps eating the grass!\" \"Pull her head up with the reins. Now give her a little kick.\" \"She's trotting! I'm bouncing!\" \"Rise with the rhythm. Good. Next lesson we'll canter round the arena.\""),
("horse", "notes", "Endurance ride, 50 miles. Vet check at 25: heart rate 56, sound. Saddle pad slipped, re-girthed. Hooves fine, one shoe loose. Galloped the last 3 miles. Groomed and watered at the finish."),
# tank
("tank", "narrative", "Inside the turret it was cramped and stank of diesel and cordite. Sergeant Weber pressed his eyes to the periscope as the tracks churned through the mud. The gunner traversed the main gun toward the treeline, and the loader slammed another shell into the breech."),
("tank", "notes", "Platoon log. Crew of 4: commander, gunner, loader, driver. Tracks repaired, two links replaced. 120 mm main gun boresighted. Hatch closed under artillery. Fuel 60%. Advanced 12 km. Armour held a hit on the glacis."),
("tank", "dialogue", "\"Driver, advance. Gunner, target the bunker at two o'clock.\" \"Traversing turret. Identified.\" \"Loader, sabot round.\" \"Loaded!\" \"Fire!\" \"Hit. Driver, keep the tracks moving, we're too exposed on this ridge with the hatches open.\""),
# sleigh
("sleigh", "narrative", "Bundled under a fur rug, Anya laughed as the bells on the harness jingled. Two black horses trotted through the snowy birch wood, and the curved runners glided over the white road. The driver, perched up front with his whip, called out as the lights of the dacha appeared."),
("sleigh", "letter", "Dear Mother, On Christmas Eve we rode to church in the old painted carriage-on-runners, wrapped in blankets, the harness bells ringing. The snow hissed under us and the stars were brilliant. Uncle drove, the team steaming in the cold. Your Katya"),
("sleigh", "notes", "Winter fair, Quebec. Horse-drawn ride through the maple forest, 30 min. Bells on the harness. Wooden runners, red painted body. Bearskin blankets over our knees. Driver offered hot cider at the turnaround."),
# lift
("lift", "narrative", "Dev pressed the button for the forty-second floor and the doors slid shut. Soft music played. His ears popped as the numbers climbed on the little display, and he caught his tired reflection in the mirrored wall. A chime sounded, the floor shuddered to a stop, and the doors opened onto the office."),
("lift", "dialogue", "\"Going up?\" \"Yes, twelve, please.\" \"Hold the doors!\" \"Oh no, it's stuck between floors.\" \"Press the alarm button.\" \"Hello? There are five of us in here.\" \"Stay calm, an engineer's on the way. Don't force the doors open.\""),
("lift", "notes", "Building maintenance. Car 2 out of service, cable inspection. Max load 8 persons / 630 kg. Floor buttons 3 and 7 sticking. Door sensor fault. Shaft lights out at level 15. Rode it to the roof plant room."),
# barge
("barge", "narrative", "At two miles an hour, the long steel hull chugged along the Grand Union canal. Peter stood at the tiller at the stern while his wife opened the lock gates with a windlass. Water churned as the chamber filled, raising them to the next level beside a pub garden."),
("barge", "notes", "Canal holiday, Llangollen. 62 ft, sleeps 4. Tiller steering, top speed 4 mph. 21 locks today, gates heavy. Crossed the Pontcysyllte aqueduct. Moored overnight with pins. Water tank refilled at the wharf."),
("barge", "letter", "Dear Ruth, We are drifting through Burgundy on a flat-bottomed canal hire. It's slow, so slow that joggers on the towpath overtake us. Each lock keeper waves. We moor in villages and buy bread. Love from the deck, Gil and May"),
# donkey
("donkey", "narrative", "On Santorini, Elena refused the cable car and climbed onto the sturdy grey animal instead. It brayed loudly, flicked its long ears, and plodded up the 588 steps from the old port, stopping whenever it pleased. The handler tapped its rump with a stick and laughed at her terror."),
("donkey", "dialogue", "\"Why won't he move?\" \"He's stubborn. Give him a carrot.\" \"His ears are enormous!\" \"Hold the saddle tight on the steep bit of the path.\" \"He just brayed at me!\" \"Hee-haw, that means he likes you. Now gently kick.\""),
("donkey", "letter", "Dear Pip, At the seaside today I had a ride on a little grey fellow with long floppy ears called Ned. He walked along the sand very slowly and stopped to eat a lolly stick. A man led him with a rope. He made a funny hee-haw noise. Love, Molly"),
# elephant
("elephant", "narrative", "The mahout tapped the great animal behind its ear, and it lowered itself so Arjun could climb into the howdah on its back. As it rose he swayed high above the jungle. It tore down branches with its trunk, flapping enormous ears, and waded through the river spraying water."),
("elephant", "notes", "Jaipur, Amber Fort. Climbed into the howdah from a platform. Mahout sat on the neck. Swaying gait, slow, high up. Trunk swung to grab a banana. Painted forehead. Ride 15 min up to the fort gate."),
("elephant", "dialogue", "\"Sit on its neck and hold the rope.\" \"It's so high up! Its skin is like sandpaper.\" \"Tap behind the ear to turn.\" \"It's spraying water from its trunk!\" \"That's how it cools down. Duck, it'll spray you next.\""),
# hearse
("hearse", "narrative", "From the passenger seat of the long black vehicle, Norman glanced at the polished coffin behind him, wreathed in white lilies and the word 'MUM' in carnations. He drove at walking pace, the mourners' cars following, while an undertaker in a top hat walked in front toward the cemetery gates."),
("hearse", "notes", "Funeral director log. Collection 10:00 from the chapel of rest. Coffin loaded in the rear deck, flowers arranged. Drove at procession speed, 15 mph. Two limousines followed. Arrival at the crematorium 11:15. Pallbearers unloaded."),
("hearse", "letter", "Dear Sally, I never expected to drive for Fisher & Sons. Every day I drive the long black car with the glass sides, the casket behind me, the families following in procession. It is solemn work, and I wear my black gloves and walk slowly. Yours, Harold"),
# chariot
("chariot", "narrative", "Gripping the reins of four white steeds, Marcus balanced on the small platform as the wheels thundered round the Circus Maximus. The crowd roared. A rival's axle splintered beside him. He leaned into the turn at the spina, whip cracking, sand flying from his iron-shod wheels."),
("chariot", "dialogue", "\"Charioteer of the Greens, are you ready?\" \"My team is harnessed, and the axle is greased.\" \"Watch the turning post, Messala's wheels have blades.\" \"I'll stand firm on the platform.\" \"May Jupiter guide your team across the arena sand.\""),
("chariot", "notes", "Battle of Kadesh, scribe record. Pharaoh rode at the front, archer beside the driver. Two-wheeled, light wooden frame, drawn by a pair. 2,000 of them in the army. Wheels with six spokes. Hittite version carries three men."),
# kart
("kart", "narrative", "Zara squeezed into the tiny seat, her knees almost touching the steering wheel, her helmet buzzing with the engine just behind her back. The marshal waved the flag and she floored it, inches above the tarmac, sliding around the hairpin and bumping her brother off the tyre barrier."),
("kart", "dialogue", "\"Strap the helmet tighter.\" \"There's no gearbox, just two pedals?\" \"Right is go, left is stop. You're barely off the ground, so corners feel fast.\" \"I lapped my dad twice!\" \"Check the timing screen in the pit lane.\""),
("kart", "notes", "Indoor track, 15 laps. Best lap 32.4 s. Car #7, pulls left. Helmet and balaclava. Black flag for bumping. Tyre wall at turn 4. Grand prix result: 3rd of 12. Seat too big, add a pad."),
# zeppelin
("zeppelin", "narrative", "In 1936, Greta stood at the slanted windows of the passenger gondola as the vast silver hull drifted over the Atlantic. Above her, gas cells of hydrogen kept them aloft. She dined on fine china in the salon, and the shadow of the cigar-shaped craft slid slowly across the waves below."),
("zeppelin", "letter", "Dear Hans, I am writing from the lounge of the Hindenburg, floating at 650 feet above the ocean. It is utterly silent, and the dining room has a piano made of aluminium. There is a pressurised smoking room, of all things. We land at Lakehurst on Friday. Your Liesl"),
("zeppelin", "notes", "Graf flight log. Hull 236 m, hydrogen cells 16. Cruising 120 km/h at 200 m. Passengers 20, in cabins inside the gondola. Mooring mast at Friedrichshafen. Docking lines dropped to the ground crew."),
# yak
("yak", "narrative", "High on the Tibetan plateau, Tenzin rode the shaggy black animal along a pass at 5,000 metres. Its thick hair hung almost to the snow, and its curved horns swayed with each sure-footed step. He sipped butter tea at the herders' camp, while it grunted contentedly beside him."),
("yak", "letter", "Dear Mira, I'm in Ladakh and today I rode a long-haired beast of the Himalaya, all black fur and horns, up to a monastery. It grunts instead of mooing. The herders make cheese from its milk and burn its dung. Hard saddle but very steady. Love, Arun"),
("yak", "dialogue", "\"Will it carry me over the pass?\" \"Of course, they're born for the altitude. They grunt, but they're gentle.\" \"Its fur is so long.\" \"Keeps it warm at minus thirty. Mind the horns when it turns.\" \"Can I give it some salt?\""),
# punt
("punt", "narrative", "Standing on the square platform at the end of the flat-bottomed craft, Ollie pushed the long pole into the riverbed and walked it back along his hands. They glided past King's College chapel on the Cam. His pole stuck in the mud, and for one terrible moment he dangled above the water."),
("punt", "dialogue", "\"Lift the pole hand over hand and let it drop behind you.\" \"It's stuck in the mud!\" \"Let go before you fall in!\" \"Phew. The tourists on the bridge are laughing.\" \"Every student does it once. Steer us past the Mathematical Bridge.\""),
("punt", "notes", "Cambridge, Saturday. Hired from Scudamore's, £30/hr. Chauffeured: guide pushed with a 16 ft pole from the back. Flat, square bow. Passed under Bridge of Sighs. Picnic on the cushions. Pole lost once, retrieved."),
("car", "narrative", "Priya reversed out of the driveway, checking the wing mirrors, then indicated left at the junction. The heater blew on her feet, the wipers squeaked across the windscreen, and the satnav told her to take the second exit at the roundabout. She parked on the high street and fed coins into the pay-and-display machine."),
("bus", "narrative", "Old Mr Ferris always took the front seat on the lower deck so he could chat to the driver. Schoolchildren piled on at the academy, flashing their passes, and the vehicle knelt with a hiss to let a woman with a pram aboard. At the depot it was the end of the route, and everyone had to get off."),
]

out = []
for k, (g, form, text) in enumerate(R):
    acc = ACCEPT[g]
    pool = [d for c, ds in POOL.items() if c != CAT[g] for d in ds if not has_word(text, d) and d not in acc.split("|")]
    pool = pool[k % len(pool):] + pool[:k % len(pool)]
    ds = []
    for d in pool:
        if CAT.get(d) not in [CAT.get(x) for x in ds] or len(ds) >= 3: ds.append(d)
        if len(ds) == 4: break
    out.append({"gold": g, "accept": acc, "text": text, "probe": PROBE, "form": form, "distractors": ds})
with open("/home/ek/wgmn/looplens/data/e87/raw/vehicle.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
print(len(out))
