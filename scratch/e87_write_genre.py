#%% E87 genre rows: writes data/e87/raw/genre.jsonl
import json
import os
import random
import re

PROBE = "What kind of text is this? Answer in one word."
POOL = ["recipe", "sermon", "resume", "menu", "forecast", "contract", "prayer", "memo", "lecture", "riddle", "joke", "receipt", "editorial", "interview", "poem", "script", "lease", "pledge", "oath", "petition", "survey", "quiz", "ballot", "hymn", "haiku", "warranty", "prescription", "agenda", "brochure", "fable", "essay", "novel", "tweet", "anthem", "certificate", "transcript", "speech", "toast", "manual", "complaint"]
CONFLICT = {
    "toast": "speech sermon lecture prayer", "speech": "lecture sermon toast editorial transcript", "lecture": "speech sermon transcript essay",
    "sermon": "speech lecture prayer hymn", "prayer": "hymn poem sermon pledge oath anthem", "hymn": "prayer poem anthem sermon haiku",
    "poem": "haiku hymn anthem riddle prayer", "haiku": "poem hymn anthem riddle", "riddle": "joke quiz poem haiku fable",
    "joke": "riddle fable script tweet", "fable": "novel riddle joke", "pledge": "oath prayer anthem petition contract",
    "oath": "pledge prayer contract certificate", "contract": "lease warranty certificate", "lease": "contract warranty",
    "will": "contract lease certificate", "warranty": "contract lease certificate manual receipt brochure",
    "memo": "minutes agenda transcript", "minutes": "memo agenda transcript", "agenda": "minutes memo",
    "review": "editorial essay complaint tweet", "editorial": "essay speech petition complaint", "complaint": "petition tweet editorial memo",
    "petition": "complaint ballot survey pledge editorial", "survey": "quiz ballot petition", "quiz": "survey riddle ballot",
    "ballot": "survey quiz petition", "interview": "transcript script resume", "script": "interview transcript novel joke",
    "resume": "certificate interview", "menu": "recipe receipt brochure", "recipe": "menu manual", "receipt": "menu warranty prescription",
    "ticket": "receipt certificate brochure", "prescription": "receipt manual", "manual": "warranty recipe brochure prescription",
    "warning": "manual prescription", "forecast": "tweet", "brochure": "menu manual warranty", "tweet": "complaint joke editorial",
}
ACCEPT = {
    "recipe": "recipe|recipes", "sermon": "sermon|sermons|homily", "resume": "resume|résumé|CV", "menu": "menu|menus", "forecast": "forecast|forecasts",
    "toast": "toast|toasts", "complaint": "complaint|complaints", "contract": "contract|contracts", "prayer": "prayer|prayers",
    "memo": "memo|memorandum", "lecture": "lecture|lectures", "review": "review|reviews", "manual": "manual|instructions", "speech": "speech|speeches|address",
    "riddle": "riddle|riddles", "joke": "joke|jokes", "warning": "warning|warnings", "receipt": "receipt|receipts", "will": "will|testament",
    "editorial": "editorial|op-ed", "interview": "interview|interviews", "poem": "poem|poetry", "script": "script|screenplay|play", "lease": "lease|tenancy",
    "pledge": "pledge|pledges", "oath": "oath|vow", "petition": "petition|petitions", "survey": "survey|questionnaire", "quiz": "quiz|trivia",
    "ballot": "ballot|ballots", "hymn": "hymn|hymns", "haiku": "haiku", "warranty": "warranty|guarantee", "ticket": "ticket|tickets",
    "prescription": "prescription|prescriptions", "agenda": "agenda|agendas", "minutes": "minutes", "brochure": "brochure|pamphlet|leaflet",
    "fable": "fable|fables", "tweet": "tweet|tweets|post",
}

R = [
# recipe
("recipe", "notes", "Whisk two eggs with a pinch of salt until frothy. Fold in the flour a spoonful at a time, then let the batter rest for ten minutes. Heat butter in a wide pan over medium flame, pour in a thin layer, and flip once the edges turn golden. Serves four."),
("recipe", "narrative", "Start the night before by soaking the chickpeas in cold water. In the morning, drain them, add garlic, tahini and the juice of one lemon, and blend until smooth, loosening with a splash of the soaking liquid. Finish with olive oil, paprika and chopped parsley before serving."),
("recipe", "notes", "Prep time: 20 min. Bake: 45 min at 180C. Ingredients: 3 ripe bananas, 1 cup sugar, 2 cups flour, 1 tsp baking soda, half a cup melted butter. Mash the bananas, stir in the wet ingredients, then the dry. Pour into a greased loaf tin and bake until a skewer comes out clean."),
# sermon
("sermon", "narrative", "Brothers and sisters, this morning's reading from Luke tells of a shepherd who leaves ninety-nine sheep to search for one. Some of you sitting in these pews have felt like that lost sheep this week. Hear me: the Lord does not count you as a statistic. He comes looking, and He rejoices when you are found."),
("sermon", "narrative", "Turn with me to the book of Ruth. Here is a widow with every reason to go home, yet she says, where you go, I will go. Church, faithfulness is not a feeling on Sunday. It is a choice we make on Monday, in the kitchen and at the office, when nobody is watching but God."),
("sermon", "narrative", "Before we take communion today, consider the parable of the sower. The seed was the same everywhere; only the soil differed. So I ask this congregation: what kind of ground is your heart this season? Rocky, thorny, or ready? Let us pray that the Word takes root among us."),
# resume
("resume", "notes", "Maria Okafor. Senior Data Analyst, Brightline Logistics, 2019 to present: built forecasting dashboards that cut stock shortages by 30 percent; led a team of four. Analyst, City Transit Authority, 2016 to 2019. Education: BSc Statistics, University of Leeds. Skills: SQL, Python, Tableau. References available on request."),
("resume", "notes", "OBJECTIVE: Seeking a position as a line cook in a fast-paced kitchen. EXPERIENCE: Prep cook, Luigi's Trattoria (2021 to 2024), handled pasta station on weekends. Dishwasher, Harbor Diner (2019 to 2021). CERTIFICATIONS: ServSafe Food Handler. LANGUAGES: English, Spanish. Available evenings and weekends."),
("resume", "notes", "Daniel Reyes, Austin, TX, d.reyes@mailbox.com. Professional Summary: mechanical engineer with eight years designing HVAC systems for hospitals. Work History: Lead Engineer, Coolbreeze Systems, 2020 to now; Project Engineer, Fenwick and Sons, 2016 to 2020. Education: BS Mechanical Engineering, Texas A&M. Licensed PE."),
# menu
("menu", "notes", "STARTERS: Roasted beet salad with goat cheese, 9. French onion soup, 8. MAINS: Pan-seared salmon with lemon butter and asparagus, 24. Ribeye steak, hand-cut fries, 31. Wild mushroom risotto (V), 19. DESSERTS: Crème brûlée, 8. Please inform your server of any allergies. Gratuity added for parties of six or more."),
("menu", "notes", "Breakfast served until 11 am. Two eggs any style with toast and hash browns, $7.50. Buttermilk pancakes, short stack $6, full stack $8. Add bacon or sausage, $2. Bottomless coffee, $2.25. Fresh-squeezed orange juice, small $3, large $4.50. Kids under ten: ask about our smiley-face waffle."),
("menu", "notes", "Today's specials from the wood-fired oven: Margherita, 12. Diavola with spicy salami and chili honey, 15. Quattro formaggi, 14. Sides: garlic knots, 5; Caesar salad, 7. Drinks: house red or white by the glass, 8; local IPA on tap, 6. Gluten-free crust available for an extra 3."),
# forecast
("forecast", "narrative", "Tonight, skies clear out with lows near 41 in the valleys. Tomorrow starts sunny, but clouds build by afternoon ahead of a cold front, with a 60 percent chance of thunderstorms after 4 pm. Winds from the southwest at 10 to 20 miles per hour. Highs in the upper sixties."),
("forecast", "notes", "Saturday: patchy fog early, then partly cloudy, high 18C. Saturday night: rain developing after midnight, 5 to 10 mm possible. Sunday: showers tapering off by noon, breezy, high 14C. Monday: dry and cooler, frost likely in sheltered areas overnight. UV index low throughout."),
("forecast", "narrative", "Heavy snow is expected to move into the mountains by Thursday morning, with eight to twelve inches above 6,000 feet. Travel over the passes will become difficult by evening. Down in the city, expect a cold rain mixing with sleet. Conditions improve Friday, with sunshine returning for the weekend."),
# toast
("toast", "narrative", "If everyone could raise a glass, please. I've known Priya since we were seven and she bit me over a crayon. Tonight I watched her marry the one person patient enough to share her snacks. Sam, welcome to the family, and good luck. To the happy couple!"),
("toast", "narrative", "Forty years ago my parents opened a tiny bakery with one oven and a loan they could barely repay. Look at this room now. Mom, Dad, everything good in our lives started with your flour-covered hands. So glasses up, everyone: here's to forty more years. Cheers!"),
("toast", "narrative", "Okay, okay, quiet down for a second. Jonah, you have finally finished that doctorate, after six years and roughly four thousand cups of coffee. Nobody in this bar understands your thesis, but we are all very proud of you. Drink up, Doctor. This round is on me."),
# complaint
("complaint", "letter", "To whom it may concern, on March 3 I ordered a blue armchair from your website and paid in full. It arrived two weeks late, scratched, and grey. Three calls to your customer service line went unanswered. I expect a full refund or a replacement within ten days, or I will contact my bank."),
("complaint", "letter", "Dear Manager, I'm writing about last night's dinner at your Elm Street branch. We waited fifty minutes for cold pasta, and when I mentioned it, the waiter rolled his eyes. I have eaten there for years and have never been treated so rudely. I would appreciate a response explaining how you will fix this."),
("complaint", "letter", "Dear Councillor Hughes, for the third month running the bins on Larch Road have not been collected. Rubbish is piling up, foxes are tearing the bags open, and the smell reaches our children's bedroom windows. We pay our council tax on time. Please tell us when the service will resume and why it failed."),
# contract
("contract", "notes", "1. The Contractor shall complete the roof replacement described in Schedule A no later than June 30. 2. The Client shall pay 40 percent upon signing and the balance upon completion. 3. Either party may terminate this arrangement with fourteen days' written notice. 4. This document is governed by the laws of Ontario."),
("contract", "notes", "This Agreement is entered into between Nimbus Software Ltd (the Provider) and Hollis Bakeries (the Customer). The Provider shall supply the licensed software and support services as set out in Appendix B. Fees are payable monthly in advance. Neither party shall disclose confidential information. Signed by duly authorised representatives of both parties."),
("contract", "notes", "Section 7. Compensation: the Employee shall receive an annual salary of $68,000, payable biweekly. Section 8. Non-compete: for twelve months after termination, the Employee shall not work for a direct competitor within fifty miles. Section 9. Entire agreement: this supersedes all prior understandings, oral or written."),
# prayer
("prayer", "narrative", "Heavenly Father, we thank you for this food and for the hands that prepared it. Bless our family gathered at this table, and remember those who are hungry tonight. Give us grateful hearts and kind words for one another. In Jesus' name we ask these things. Amen."),
("prayer", "narrative", "Lord, as I lie down tonight, watch over my mother in the hospital. Guide the doctors' hands and ease her pain. Forgive me for the harsh words I spoke today, and grant me patience tomorrow. Keep us all safe until the morning comes. Amen."),
("prayer", "narrative", "Almighty God, before this season begins, we ask you to protect every player on this field from injury. Help us compete with honor, win with humility, and lose with grace. Bless our coaches and our families in the stands. We commit this game to you. Amen."),
# memo
("memo", "notes", "TO: All staff. FROM: Facilities. DATE: October 12. RE: Parking lot resurfacing. Beginning Monday, the north lot will be closed for one week. Please use the overflow garage on Pine Street and display your badge on the dashboard. Shuttle service runs every fifteen minutes. Questions to ext. 4410."),
("memo", "notes", "TO: Regional sales managers. FROM: K. Lindqvist, VP Sales. SUBJECT: Revised travel reimbursement. Effective immediately, hotel stays are capped at $180 per night and all claims must include itemized receipts. Claims submitted after thirty days will not be processed. Please share this with your teams."),
("memo", "notes", "INTERNAL. To: Night shift nurses, Ward 6. From: Head of Nursing. Re: New handover procedure. From the 1st, handovers will take place at the bedside rather than at the station, using the attached checklist. Please arrive ten minutes early for the first week. Thank you for your cooperation."),
# lecture
("lecture", "narrative", "Last week we covered supply and demand curves. Today we'll see what happens when the government sets a price ceiling. Take a look at this graph on the slide. Note where the shortage appears. This will be on the midterm, so make sure your notes capture the shaded area. Any questions before we move on?"),
("lecture", "narrative", "Good afternoon, everyone. Please find your seats. In today's session on cell biology we turn to mitochondria. By the end of the hour you should be able to explain the electron transport chain. Chapter six in your textbook covers this, and the problem set is due Friday at noon."),
("lecture", "narrative", "Right, so where did we leave off on Tuesday? The fall of the Western Roman Empire. Historians disagree about the causes, and today I want to walk you through three competing theories. Write these down: economic decline, military overreach, and political fragmentation. We'll weigh the evidence for each."),
# review
("review", "narrative", "The director's second feature is a gorgeous mess. The cinematography dazzles, especially the desert chase in the second act, but the plot collapses under its own twists. Lead actress Hana Mori gives a fierce performance that deserves a better script. Two and a half stars out of four."),
("review", "narrative", "Stayed three nights in October. The room was spotless and the bed incredibly comfy, but the walls are paper thin and the breakfast buffet ran out of eggs by eight. Staff were lovely though. Would I stay again? Probably, if the price is right. Three out of five."),
("review", "narrative", "Bought this blender in January and it is still going strong. It crushes ice in seconds and the jug is easy to clean. My only gripe is the noise, which wakes the whole house. For the price, though, I'd recommend it to anyone. Four stars."),
# manual
("manual", "notes", "Step 1: Remove the battery cover on the back of the unit. Step 2: Insert two AA batteries, matching the polarity marks. Step 3: Press and hold the POWER button for three seconds until the LED blinks blue. Troubleshooting: if the LED does not light, check the batteries are seated correctly."),
("manual", "notes", "Section 4.2 Cleaning the filter. Turn off the appliance and unplug it from the mains. Lift the front panel and slide the filter out gently. Rinse under lukewarm water; do not use detergent. Allow to dry completely before reinserting. Repeat every two weeks for best performance."),
("manual", "notes", "Before first use, read all safety information. To set the clock, press MODE twice, then use the arrow keys to adjust hours and minutes. Press SET to confirm. To reset to factory settings, hold MODE and SET together for ten seconds. See page 14 for a list of error codes."),
# speech
("speech", "narrative", "My fellow citizens, four years ago you trusted me with this office, and tonight I stand before you to ask for that trust again. We have built new schools, repaired our bridges, and brought jobs back to this county. But the work is not finished. Together, we will finish it."),
("speech", "narrative", "Graduates, families, faculty: thank you. When I sat where you are sitting, I had no idea what I wanted to do. Here is my advice. Be curious, be kind, and do not be afraid to fail in public. The world needs what only you can give. Congratulations, class of 2026!"),
("speech", "narrative", "Comrades, the factory owners say they cannot afford a fair wage. Yet their profits doubled last year. We are not asking for charity. We are asking for what we have earned with our backs and our hands. If they will not listen to us today, they will hear us on the picket line tomorrow!"),
# riddle
("riddle", "narrative", "I have keys but open no locks. I have space but no room. You can enter, but you cannot go outside. I sit on desks in offices and schools, and fingers tap me all day long. What am I?"),
("riddle", "narrative", "The more of me you take, the more you leave behind. I follow you in sunlight and vanish in the dark, yet I am not your shadow. Each one you make marks where you have been. What am I?"),
("riddle", "narrative", "I speak without a mouth and hear without ears. I have no body, but I come alive with the wind. Shout across a canyon and I will answer you back, always with your own words. Who am I?"),
# joke
("joke", "dialogue", "A man walks into a library and asks the librarian for books about paranoia. She leans over the desk, glances nervously around the empty room, and whispers, they're right behind you. Get it? Because paranoid people think someone is following them."),
("joke", "dialogue", "Knock knock. Who's there? Lettuce. Lettuce who? Lettuce in, it's freezing out here, and my leaves are wilting! And then the cabbage, standing behind the lettuce, says, honestly, I'm just here for the punchline."),
("joke", "dialogue", "So a horse walks into a bar, and the bartender looks up and says, hey, why the long face? The horse sighs and says, my wife just left me for a zebra. She said I was too black and white about everything."),
# warning
("warning", "notes", "DANGER: HIGH VOLTAGE. Keep out. Contact with internal parts may cause serious injury or death. Only authorized personnel may open this panel. Disconnect power and lock out the breaker before servicing. Wear insulated gloves at all times."),
("warning", "notes", "CAUTION: Contents under pressure. Do not puncture or incinerate. Keep away from heat, sparks and open flame. Do not spray near eyes. Keep out of reach of children. If swallowed, seek medical attention immediately and show this container to the doctor."),
("warning", "notes", "Attention swimmers: strong rip currents present today. No lifeguard on duty after 5 pm. Do not swim alone or beyond the red flags. If caught in a current, swim parallel to the shore until free. Jellyfish have been sighted near the pier."),
# receipt
("receipt", "notes", "GREENLEAF MARKET, Store 0213. 2x Organic milk 1L, 3.98. Sourdough loaf, 4.50. Bananas 1.2 kg, 1.44. Subtotal 9.92. Tax 0.79. TOTAL 10.71. Paid VISA ending 4821. Change due 0.00. Thank you for shopping with us! Returns accepted within 30 days with this slip."),
("receipt", "notes", "Corner Garage Auto Repair. Date: 06/14. Oil change, 39.99. Wiper blades (pair), 24.00. Labor, 0.5 hr, 45.00. Subtotal 108.99. Sales tax 7.08. Amount paid: 116.07, cash. Customer copy. Thank you for your business, Mr. Patel. Next service due at 48,000 miles."),
("receipt", "notes", "Café Lumen, table 7, server Ana. 1 flat white 3.80, 1 croissant 2.90, 1 avocado toast 9.50. Total 16.20. Card payment approved, auth code 55291. Tip 2.00. Please keep this slip for your records. Wi-Fi password: lumen2024."),
# will
("will", "notes", "I, Harold James Whitcombe, being of sound mind, revoke all previous such documents. I leave my house on Birch Lane to my daughter Elaine, my coin collection to my grandson Peter, and the residue of my estate to the Lifeboat Society. I appoint my brother Roy as executor."),
("will", "notes", "Upon my death, I direct that my debts and funeral expenses be paid first. I bequeath my piano to the Riverside Community School and my savings, to be divided equally, to my three nieces. My dog, Biscuit, shall go to my neighbour Mrs. Ortega, with five hundred dollars for her care."),
("will", "notes", "Article III: I give my wedding ring to my son Marcus and all my paintings to my partner, Lena Fischer. Article IV: should any beneficiary predecease me, their share shall pass to their children. Article V: I name Lena Fischer executor of my estate. Signed in the presence of two witnesses."),
# editorial
("editorial", "narrative", "This newspaper has long supported the downtown library, and we urge the city council to reject the proposed budget cuts. Closing branches on weekends would hurt the families who can least afford internet at home. The council should find savings elsewhere, and voters should remember this vote in November."),
("editorial", "narrative", "The board's decision to raise tram fares for the third time in two years is a mistake. Ridership is already falling, and higher prices will push more commuters into cars. We believe the region deserves a transit system funded fairly, not one balanced on the backs of the poorest riders. Our editors call on the board to reconsider."),
("editorial", "narrative", "It is time for the state to ban phones in classrooms. Teachers tell us their students cannot focus, and the research is increasingly clear. This publication does not take such positions lightly, but the evidence leaves little doubt. Lawmakers should act before the next school year begins."),
# interview
("interview", "dialogue", "Q: You grew up on a farm in Nebraska. How did that shape your music? A: Completely. My dad played fiddle on the porch every night, and I'd fall asleep to it. Q: Your new album is darker than the last. Why? A: Honestly, it was a rough couple of years. I needed to write through it."),
("interview", "dialogue", "Thanks for coming in, Ms. Chen. Tell me a little about why you applied for this position. Well, I've followed your company's work in renewable energy for years. And what would you say is your greatest weakness? Probably that I take on too much. Can you give an example?"),
("interview", "dialogue", "Reporter: Coach, your team was down by twenty at halftime. What changed? Coach Bell: We stopped forcing passes and started trusting each other. Reporter: Is the injury to Okoro serious? Coach Bell: We'll know more after the scan tomorrow. Right now, I'm just proud of these guys."),
# poem
("poem", "notes", "The river does not hurry, / yet it reaches the sea; / the willow does not argue / with the wind that bends the tree. / So let me learn their patience, / and when the evening falls, / be quiet as the water / that sings beneath the walls."),
("poem", "notes", "My grandmother's hands were maps / of every bread she kneaded, / every coat she mended / in the lamplight of a winter / that never seemed to end. / I hold them in my memory / like warm stones from a river, / smooth, and heavy, and mine."),
("poem", "notes", "Under the streetlight, rain / writes silver on the pavement, / and the city, half asleep, / murmurs its long sentences / of traffic and of longing. / I walk home through the verses / no one else will read, / my collar up, my heart wide open."),
# script
("script", "dialogue", "INT. KITCHEN - NIGHT. MARGARET (60s) stands at the sink, staring out the window. DAVID enters, dripping wet. DAVID: The car broke down again. MARGARET (without turning): Of course it did. She hands him a towel. A long beat. DAVID: Mom, we need to talk about the house. CUT TO:"),
("script", "dialogue", "EXT. DESERT HIGHWAY - DAY. A dusty pickup speeds past the camera. INSIDE THE TRUCK: JESSE grips the wheel while LUCIA studies a map. LUCIA: We missed the turn twenty miles back. JESSE: We didn't miss anything. LUCIA (V.O.): He always said that. He was always wrong. FADE OUT."),
("script", "dialogue", "ACT TWO, SCENE THREE. A garden at dusk. Enter ROSALIND, carrying a lantern. ROSALIND: Is anyone there? Enter TOBIAS from behind the hedge. TOBIAS (aside): She must not see the letter. ROSALIND: Tobias! You frightened me. They sit on the bench. Lights dim slowly."),
# lease
("lease", "notes", "The Landlord agrees to rent to the Tenant the apartment at 14 Maple Court, Unit 3B, for a term of twelve months beginning September 1. Monthly rent of $1,450 is due on the first day of each month. A security deposit of one month's rent is required. No pets without written consent."),
("lease", "notes", "Clause 12. The Lessee shall keep the premises clean and in good repair and shall not sublet any part without the Lessor's written approval. Clause 13. The Lessor may enter the unit with 24 hours' notice for inspection. Clause 14. Late rent incurs a fee of $50 after the fifth day."),
("lease", "notes", "Premises: retail unit, ground floor, 88 Harbour Street. Term: five years from 1 April, with an option to renew. Annual rent: £32,000 payable quarterly in advance, reviewed every two years. Use: café and bakery only. The occupier is responsible for internal repairs and business rates."),
# pledge
("pledge", "narrative", "I promise to do my best to love God and serve my country, to help other people at all times, and to obey the rules of my troop. I will be honest, kind and brave, and I will try to leave every campsite better than I found it."),
("pledge", "narrative", "As a member of this chapter, I commit to giving at least twenty hours of volunteer service each semester, to treating every brother with respect, and to upholding the values of scholarship and charity on which our house was founded. These things I solemnly promise."),
("pledge", "narrative", "I promise to protect our ocean. I will carry a reusable bottle, refuse plastic straws, and pick up three pieces of litter every time I visit the beach. I will teach my friends and family to do the same. Signed this day by the students of Coral Bay Elementary."),
# oath
("oath", "narrative", "I do solemnly swear that I will faithfully execute the office of Mayor of this city, and will to the best of my ability preserve, protect and defend its charter and the laws of this state, so help me God."),
("oath", "narrative", "Do you swear to tell the truth, the whole truth, and nothing but the truth? I do. Please state your full name for the court record. Ellen Marie Doyle. Thank you, you may be seated in the witness box."),
("oath", "narrative", "I swear by Apollo the physician, and by all the gods and goddesses, that I will fulfil according to my ability and judgement this covenant: I will use treatment to help the sick, never with a view to injury and wrongdoing, and I will keep the secrets of my patients."),
# petition
("petition", "notes", "We, the undersigned residents of Oakfield, call on the County Highways Department to install a pedestrian crossing outside St. Anne's Primary School. Three children have been struck by cars on this road in two years. Please add your name, address and signature below. Target: 1,000 signatures by May."),
("petition", "notes", "To the Board of Education: we, the parents and students of Westbrook High, request that the music program be saved from next year's cuts. Music teaches discipline and teamwork, and for many students it is the reason they come to school. Name, grade, signature: ____."),
("petition", "notes", "Save the Elm Park oak! The developers want to cut down a 300-year-old tree to build a car park. We demand that the council refuse planning permission. Every signature counts. Sign now and share with your neighbours. 4,312 people have signed so far."),
# survey
("survey", "notes", "1. How satisfied were you with your recent stay? (Very satisfied / Satisfied / Neutral / Dissatisfied / Very dissatisfied) 2. How likely are you to recommend us to a friend, on a scale of 0 to 10? 3. What could we do better? (optional) Thank you for taking five minutes to share your feedback."),
("survey", "notes", "Section B: Your household. How many people live in your home? How many cars does your household own? On a typical weekday, how do you travel to work? Tick all that apply: bus, train, car, bicycle, on foot, other. Your answers are anonymous and will help plan local transport."),
("survey", "notes", "Please rate the following statements from 1 (strongly disagree) to 5 (strongly agree). My manager gives me useful feedback. I have the tools I need to do my job. I would still like to work here in two years. Responses are confidential and reported only in aggregate."),
# quiz
("quiz", "notes", "Round three: geography. 1. What is the capital of Australia? 2. Which river flows through Baghdad? 3. Name the smallest country in the world by area. 4. Mount Kilimanjaro is in which country? Teams, write your answers on the sheet and hand them in before the music round. Two points each."),
("quiz", "notes", "Chapter 5 check. Name: ______. 1. What gas do plants absorb during photosynthesis? a) oxygen b) carbon dioxide c) nitrogen. 2. True or false: the heart has four chambers. 3. Label the parts of the flower in the diagram. You have fifteen minutes. No notes allowed."),
("quiz", "notes", "Which classic sitcom character are you? Question 1: It's Friday night. Do you (a) host a dinner party, (b) stay in with a book, or (c) go out dancing until dawn? Question 2: Pick a snack: popcorn, sushi or cheesecake. Count your answers to find out your result!"),
# ballot
("ballot", "notes", "Vote for ONE. For Governor: [ ] Elena Marsh, Democratic. [ ] Robert Kline, Republican. [ ] Dana Wu, Green. Write-in: ________. Measure 4: Shall the county issue $50 million in bonds to repair roads? [ ] Yes [ ] No. Fill in the box completely using a black pen."),
("ballot", "notes", "Student council election, Hillcrest Middle School. President (choose one): Jamal Ortiz, Sophie Turner, Ben Akers. Treasurer (choose one): Lily Park, Omar Haddad. Fold this paper once and place it in the box at the front of the gym. Results announced Friday."),
("ballot", "notes", "Union members: mark X next to your choice. Do you accept the company's offer of a 3 percent raise and two additional days of leave? YES ___ NO ___. Papers must be returned in the sealed envelope by 5 pm on 9 December. Spoiled papers will not be counted."),
# hymn
("hymn", "notes", "Verse 2: When storms of life are raging, / and waves around me roll, / I lift my eyes to heaven, / where rest awaits my soul. / Refrain: O sing, my heart, rejoice, / and praise the Lord above; / for He has filled my emptiness / with everlasting love."),
("hymn", "notes", "Holy Father, King of morning, / light that breaks upon the hill, / every creature, every nation / bows before your gracious will. / Alleluia, alleluia, / let the choir and people sing. Congregation please stand for the final verse, number 214 in your books."),
("hymn", "notes", "Praise the Maker of the mountains, / praise the One who calms the sea; / all the saints in glory chanting, / Holy, holy, sing to Thee. / (Organ interlude) / Lift your voices, all ye faithful, / let the rafters ring today. Tune: Westminster Abbey, 8.7.8.7.8.7."),
# haiku
("haiku", "notes", "Old pond, autumn dusk / a single frog leaps inside / the water's soft sound. Next, from the student collection, three lines on spring: cherry blossoms fall / on the sleeping cat's warm back / she does not wake up. Five, seven, five syllables, as the form demands."),
("haiku", "notes", "first snow on the gate / my father's footprints vanish / before I reach them. Written by Kenji Morita, age eleven, winner of this year's seventeen-syllable competition. His teacher praised the seasonal word and the quiet turn in the final line."),
("haiku", "notes", "Morning commute verses, number twelve: / train doors close too soon / a stranger's umbrella drips / onto my shoelace. / Number thirteen: / summer heat at noon / the office fan turns its head / away from my desk."),
# warranty
("warranty", "notes", "Limited coverage. The manufacturer covers this vacuum cleaner against defects in materials and workmanship for two years from the date of purchase. Coverage excludes damage caused by misuse, accidents, or unauthorized repair. To make a claim, return the product with proof of purchase to an authorized service center."),
("warranty", "notes", "Your new tyres are covered for 50,000 miles or five years, whichever comes first. If a tyre fails due to a manufacturing defect, we will replace it free of charge for the first year and on a pro-rata basis thereafter. Punctures and kerb damage are not covered. Keep your purchase slip."),
("warranty", "notes", "Lumora Electronics promises that this television will be free from defects for 12 months. During this period, we will repair or replace the set at no cost. This promise does not cover broken screens, power surges or commercial use. Register online within 30 days to extend coverage by six months."),
# ticket
("ticket", "notes", "ADMIT ONE. The Blue Lanterns, live at the Orpheum. Saturday, 14 March, doors 7:00 pm, show 8:00 pm. Section B, Row 12, Seat 7. General price $45.00 plus fees. No re-entry. Non-refundable. Please present this barcode at the gate."),
("ticket", "notes", "Northern Rail. From: York. To: Edinburgh Waverley. Date: 22 Aug. Departs 09:14, Coach C, Seat 42 (window). Off-peak single, adult. Price £38.60. Valid only on the train shown. Must be shown to staff on request. Not transferable."),
("ticket", "notes", "Valley Regional Airlines, boarding pass. Passenger: OKONKWO/AMARA MS. Flight VR 208, Denver to Boise. Gate 14, boarding 15:20, seat 9A. Group 2. Carry-on: one bag. Gate closes fifteen minutes before departure."),
# prescription
("prescription", "notes", "Patient: Thomas Bell, DOB 04/11/1958. Rx: Amoxicillin 500 mg capsules. Sig: take one capsule by mouth three times daily for 10 days. Dispense: 30. Refills: 0. Dr. Anita Rao, MD, license no. 77213. Signature: ____. Date: 2/9."),
("prescription", "notes", "Rx Lisinopril 10 mg tablets, #90. Take one tablet by mouth every morning for blood pressure. Refills: 3. Generic substitution permitted. For: Gloria Mendes, age 67. Prescriber: Dr. Felix Hartmann, Riverside Family Clinic, DEA BH1234563."),
("prescription", "notes", "Optometry clinic. Right eye: sphere -2.25, cylinder -0.50, axis 180. Left eye: sphere -2.00, cylinder -0.75, axis 175. Add: +1.25. PD 63 mm. Valid for two years. Patient: Rosa Lindgren. Optometrist: J. Sato, OD."),
# agenda
("agenda", "notes", "Board meeting, Thursday 10 am, Room 4. 1. Welcome and apologies (5 min). 2. Approval of last meeting's notes. 3. Treasurer's update on Q3 finances (15 min). 4. Proposal to renovate the community hall. 5. Any other business. 6. Date of next meeting."),
("agenda", "notes", "Day 1. 9:00 Registration and coffee. 9:30 Keynote: The future of urban farming, Dr. L. Moss. 11:00 Breakout sessions A to D. 12:30 Lunch. 14:00 Panel on water rights. 16:00 Closing remarks. Evening: networking reception at the rooftop bar."),
("agenda", "notes", "PTA meeting, 7 pm, school library. Items for discussion: spring fair volunteers; fundraising totals so far; new crossing guard schedule; parent concerns about the cafeteria. Each item has a ten-minute limit. Please send additional topics to the secretary by Monday."),
# minutes
("minutes", "notes", "Present: J. Harlow (chair), M. Singh, P. Novak, R. Adeyemi. Apologies: L. Grant. The chair opened the meeting at 7:05 pm. The treasurer reported a balance of £4,210. It was proposed by M. Singh and seconded by P. Novak that the hall fees be raised by 5 percent. Carried unanimously. Meeting closed 8:40 pm."),
("minutes", "notes", "Item 3: Website redesign. K. Duarte presented two mockups. Discussion followed regarding accessibility. Action: K. Duarte to revise mockup B by 15 May. Item 4: Holiday party. Agreed to hold it on 18 December at the usual venue. Action: T. Brooks to book catering. Next meeting: 2 June."),
("minutes", "notes", "Residents' Association, monthly meeting held 3 March. Attendance: 14 members. Matters arising: the broken streetlight on Cedar Close has been reported; no response yet. Motion to write to the council again: passed 12 to 2. Secretary noted that subscriptions are now overdue for six households."),
# brochure
("brochure", "notes", "Discover Lake Varna! Crystal waters, pine forests and charming fishing villages await. Stay at our family-run lodges, rent a kayak, or join a guided sunset cruise. Children under 12 stay free in July. Book today at lakevarna.travel and start your adventure."),
("brochure", "notes", "Welcome to Maplewood Senior Living. Our community offers private apartments, chef-prepared meals, a heated pool and 24-hour nursing support. Residents enjoy weekly outings, art classes and a lively social calendar. Call to arrange a free tour and lunch with our residents."),
("brochure", "notes", "The Harbor Science Museum: three floors of hands-on exhibits! Walk through a giant heart, launch a rocket, and meet our resident octopus. Open daily 9 to 5. Family passes from $35. Planetarium shows every hour. Free parking. Fold out the map inside to plan your visit."),
# fable
("fable", "narrative", "A crow, dying of thirst, found a pitcher with a little water at the bottom. Her beak could not reach it. So she dropped pebbles in, one by one, until the water rose to the brim, and she drank her fill. Moral: little by little does the trick."),
("fable", "narrative", "A proud oak mocked the reeds by the river for bending at every breeze. One night a great storm came. The reeds bowed low and survived, but the oak, refusing to bend, was torn up by its roots. And so the wise know that it is better to yield than to break."),
("fable", "narrative", "Once a mouse freed a lion caught in a hunter's net by gnawing through the ropes. The lion had laughed at her offer of help only days before. Now he bowed his great head in thanks. Thus no act of kindness, however small, is ever wasted."),
# tweet
("tweet", "notes", "just watched the season finale and I am NOT okay 😭😭 who gave the writers permission to do that?? I need a support group, a blanket, and at least three business days to recover. #NoSpoilers #WorstBestShowEver"),
("tweet", "notes", "Running late? Same. My train has been stuck outside Clapham for 40 minutes and the driver just announced 'a cow on the line.' London, never change. Anyway, if my boss is reading this, I promise I left the house on time. 🐄🚆 #commute"),
("tweet", "notes", "Big news: after 3 years of work, our debut album drops this Friday!! 🎉 Huge thanks to everyone who came to the tiny shows. RT to spread the word and pre-save at the link in bio. #NewMusic"),
]

random.seed(87)
rows = []
for gold, form, text in R:
    forms = ACCEPT[gold].split("|")
    bad = set(forms) | set(CONFLICT.get(gold, "").split())
    cand = [d for d in POOL if d not in bad and not re.search(rf"\b{re.escape(d)}", text, re.I)]
    rows.append({"gold": gold, "accept": ACCEPT[gold], "text": text, "probe": PROBE, "form": form, "distractors": random.sample(cand, 4)})
os.makedirs("data/e87/raw", exist_ok=True)
with open("data/e87/raw/genre.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows))
