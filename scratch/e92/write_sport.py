import json
P = ["Which sport is this about? Answer in one word.", "Which sport or game is being described here? Answer in one word.", "What sport is this? Answer in one word."]
D = {}
def g(gold, accept, dis, rows): D[gold] = (accept, dis, rows)

g("tennis", "tennis", ["golf", "squash", "badminton", "hockey"], [
("narrative", "Maria bounced the fuzzy yellow ball twice, tossed it high and swung through it with all her weight. It clipped the tape, hung a moment, and dropped over the net into the deuce court. Her opponent, sliding on the clay, could only watch. Fifteen-love."),
("dialogue", "\"Love-forty, you're in trouble.\" \"I know, I know. Just let me get my first serve in.\" \"Mind the baseline. Last game you double-faulted twice.\" \"Then I'll keep the rally going and hope she nets a backhand.\""),
("notes", "Wimbledon final notes: grass court, white clothing rule, five sets for the men. Seeds. Break point saved at 4-5. Tiebreak at six games all. Strings loosened for the humid day. Umpire's chair, ball kids, Hawk-Eye challenge on the line call."),
])
g("golf", "golf", ["tennis", "polo", "cricket", "squash"], [
("letter", "Dear Uncle Ray, I finally broke ninety on Saturday. The drive off the tee at the par four split the fairway, my approach landed on the green, and two putts later I had my bogey. The caddie says my slice is nearly gone. Come play eighteen holes next month. Yours, Tom"),
("narrative", "He squinted down the fairway, selected a seven iron from the bag and took a slow practice swing. The ball rose over the bunker, landed softly on the green and rolled to within six feet of the flag. Birdie chance. The crowd along the rope clapped politely, and a breeze ruffled the flag."),
("notes", "Course notes: hole 12, par three, water in front, pin back left. Take a longer club than it looks. Rough is thick. Greens fast and sloping toward the lake. Handicap 14. Scorecard, tees, divot repair tool, a dozen balls."),
])
g("chess", "chess", ["poker", "bridge", "judo", "polo"], [
("narrative", "Ivan stared at the board for ten minutes. His knight was pinned, his queen was exposed on the open file, and his opponent's bishop eyed the long diagonal. At last he sacrificed a rook, forcing the king into the corner. Two moves later: checkmate."),
("dialogue", "\"Why did you castle so early?\" \"To tuck my king behind the pawns. Then I'll push on the queenside.\" \"But you gave up the bishop pair.\" \"For a tempo. Watch me open the file and double my rooks.\""),
("letter", "Dear Mira, thanks for the lovely set. The carved pieces are heavy and the board folds neatly. I've been studying the Sicilian opening and a few endgames with king and pawn. Grandmaster Petrov says to always think about the zugzwang. Let's play a game by post. Love, Ben"),
])
g("rugby", "rugby", ["football", "soccer", "lacrosse", "hockey"], [
("narrative", "The scrum collapsed twice before the referee was satisfied. Then the ball came out to the fly-half, who flung it along the line to the winger. He dodged one tackler, handed off another and dived over in the corner for a try. The conversion sailed between the uprights."),
("notes", "Match report: fifteen a side, oval ball, passes must go backward. Lineout won at the five-metre mark, maul driven over for a try worth five. Props, locks, a hooker. Yellow card for a high tackle. Final whistle, thirty-one to twenty-four."),
("dialogue", "\"Get your head down in the ruck!\" \"I'm packing in at loosehead.\" \"Number eight picks up from the base and runs.\" \"Then the flanker clears out. If we get a penalty, kick for touch and set up the maul.\""),
])
g("cricket", "cricket", ["hockey", "rugby", "golf", "tennis"], [
("narrative", "The bowler ran in off his long mark and let go a fast delivery that nipped back off the seam. The batsman shouldered arms, the ball clipped his off stump, and the bails flew. The wicketkeeper and slips all roared. Eleven fielders erupted in appeal."),
("dialogue", "\"What's the score?\" \"Two hundred and ten for four, and he's on ninety-eight.\" \"One more run for a century?\" \"Or a boundary. Silly point is crowding him. The spinner's on after the lunch interval.\""),
("letter", "Dear Grandad, the match at Lord's was grand. England won the toss, batted first and the openers put on a stand of a hundred. Then the googly arrived and three wickets fell for nothing. Tea was warm, the umpire gave a no-ball twice, and I caught a six in the stands. Fondly, Jack"),
])
g("hockey", "hockey", ["lacrosse", "rugby", "polo", "soccer"], [
("narrative", "The puck skittered along the boards and she raced it down the ice, stick low. A defenseman slid in, she dipped a shoulder, and fired a wrist shot past the goalie's glove. The red light flashed, and the whole rink stood on its skates and cheered."),
("notes", "Practice plan: skate edges, power play drill, five-on-three. Faceoff in the left circle. Two minutes in the penalty box for tripping. Zamboni resurfaces between periods. Check sticks, tape the blades, pad up the goalie. Overtime is sudden death."),
("dialogue", "\"Line change!\" \"I'm back to the bench.\" \"Dump it in, chase it into the corner.\" \"Their goalie plays the puck behind the net, so pressure him.\" \"Slapshot from the point is open, so screen him.\""),
])
g("soccer", "soccer|football", ["rugby", "hockey", "lacrosse", "tennis"], [
("narrative", "The striker took the pass in stride, beat the last defender with a step-over and drove a low shot toward the far post. The keeper dived, the ball kissed the inside of the upright and nestled into the net. Fans in the stadium erupted. One-nil, in the eighty-ninth minute, and the manager hugged his assistant."),
("dialogue", "\"Offside!\" \"No, he was level.\" \"The linesman raised the flag.\" \"The referee's pointing to the spot, though. It's a penalty. The goalkeeper's been booked, and the captain's taking it.\""),
("letter", "Dear Pablo, I went to my first match at the stadium. Eleven players on each side, a midfield that never stopped running, a corner kick that led to a header and a goal. The supporters sang for ninety minutes, plus stoppage time. My scarf is now stuck in my bag. Warmly, Elena"),
])
g("poker", "poker", ["chess", "bridge", "bingo", "roulette"], [
("narrative", "He peeked at his two hole cards, then at the flop, and kept a perfect expressionless face. The pot had grown huge. When the river card fell he pushed all his chips to the center. \"All in,\" he said. His opponent folded a pair of kings."),
("dialogue", "\"I'll raise you fifty.\" \"Call.\" \"Flush draw?\" \"Maybe. I'm not telling.\" \"Straight, then. Show your cards.\" \"Full house, aces over tens. The big blind goes to Dana, and the dealer button moves left.\""),
("notes", "Table notes: Texas hold 'em, blinds 25/50, button rotates. Tells: touches ear when bluffing. Seat 3 limps with weak hands. Hand rankings: royal flush, four of a kind, full house. Don't chase a gutshot. Pot odds matter."),
])
g("karate", "karate", ["judo", "sumo", "box", "wrestle"], [
("narrative", "Kenji bowed at the edge of the dojo, tightened his white gi and knotted his black belt. He stepped forward, snapped a front kick, followed with a reverse punch and shouted a sharp kiai. The sensei nodded. He had finally mastered the kata."),
("letter", "Dear Mom, tonight I tested for my brown belt. We did kata, then kumite sparring with the whole class watching. I broke three boards with a knife-hand strike. Sensei says my stances are better. Please bring the new gi on Saturday. Love, Ryo"),
("notes", "Class plan: warm-up, stance work (zenkutsu, kiba), basic blocks, front kick, roundhouse. Kata: Heian Shodan. Sparring with pads. Belts: white, yellow, orange, green, brown, black. Respect, bowing in and out of the dojo."),
])
g("judo", "judo", ["karate", "sumo", "wrestle", "fence"], [
("narrative", "She gripped his collar and sleeve, pivoted on one foot and swept his leg out from under him. He flew over her hip and landed flat on the mat with a thud. The referee called ippon, and she bowed to her opponent with a grin."),
("dialogue", "\"Hold the lapel firmly.\" \"Then I step in and throw?\" \"Right, using your hip. Don't fight his weight, use it.\" \"And if I land on the mat, I pin him with a hold-down for twenty seconds?\" \"Exactly. Then it's ippon.\""),
("letter", "Dear Hana, the tournament was tough. I wore a blue gi against a white one, and we tried a harai goshi and a few chokes on the tatami. I lost on a half point but the coach was proud. The gentle way, he calls it. See you at the dojo. Aiko"),
])
g("football", "football", ["rugby", "soccer", "hockey", "polo"], [
("narrative", "Third and long. The quarterback took the snap, dropped back and scanned the field as the linemen collided in a pile. He launched a spiral deep to the wide receiver, who hauled it in at the ten and stumbled into the end zone. Touchdown, and the extra point was good."),
("dialogue", "\"Run a screen on first down.\" \"The linebacker will blitz.\" \"Then the running back picks him up. Snap on two. If we reach fourth down, punt.\" \"Or kick a field goal from the thirty?\" \"Not in this wind. Hail Mary if needed.\""),
("notes", "Playbook: huddle, line of scrimmage, snap count, four downs to gain ten yards. Shotgun formation. Safety, cornerback, tight end, center. Pads and helmets. Flag on the play for holding. Super Bowl Sunday, halftime show, overtime."),
])
g("badminton", "badminton", ["tennis", "squash", "golf", "cricket"], [
("narrative", "The shuttle floated up with its little feathers fluttering, and Lin leapt, smashing it down at a steep angle. Her partner dived but missed. The net was low and the court narrow, and the rally was over in a flash. Twenty-one points won the game."),
("letter", "Dear Aunt Wen, thank you for the new racket. It is so light! At the club we played doubles, with long serves and quick drops at the net. The birdie is surprisingly fast, nearly three hundred miles an hour on a smash. I hope to play you next summer. Love, Mei"),
("dialogue", "\"Use a high clear to the back line.\" \"Then she drops it short.\" \"So you rush forward and flick it over the net. Keep your wrist loose.\" \"My feathered projectile keeps going out.\" \"It's the wind. Close the hall doors.\""),
])
g("squash", "squash", ["tennis", "badminton", "polo", "golf"], [
("narrative", "The small black ball ricocheted off the front wall, kissed the side and died in the back corner. Anil lunged, but it was too low. The two of them sweated in the enclosed white room, glass back wall fogged, hunting for the T in the middle of the court."),
("notes", "Court: four walls, tin at the base of the front wall, service line, boxes in the back quarters. Rubber ball, dot indicates speed. Let and stroke calls. Racquet is smaller than most others. Drop shot, boast, volley. Games to eleven."),
("letter", "Dear Priya, I joined a club near the office. The game is fast and my lungs burn after ten minutes. We hit the ball off the front wall and rally until someone misses the tin. I wear goggles to guard my eyes. Join me on Thursday at six. Warmly, Dev"),
])
g("polo", "polo", ["hockey", "cricket", "golf", "lacrosse"], [
("narrative", "Hooves thundered across the wide green field as four riders chased a small white ball. Sofia leaned from the saddle, swung her long mallet and sent it flying between the goalposts. The pony wheeled, snorting. A bell rang and the chukka was over."),
("dialogue", "\"Change ponies at the end of the chukka.\" \"My mare is exhausted.\" \"Ride off your opponent along the line of the ball.\" \"That's a foul if you cross.\" \"Then I'll hook his mallet instead. Four a side, mind.\""),
("notes", "The sport of kings: mounted, four players per team, goals at each end, long-handled mallets, seven-minute periods called chukkas. Grooms, tack, helmets. Ponies are swapped between periods. Handicap system for each rider, from minus two to ten."),
])
g("lacrosse", "lacrosse", ["hockey", "rugby", "polo", "soccer"], [
("narrative", "She cradled the small rubber ball in the pocket of her netted stick, sprinted past a defender and whipped a shot at the goal. The goalie's pads got in the way, but the rebound dropped in. Teammates tapped sticks along the sidelines."),
("letter", "Dear Dad, our team won the conference! I scored two goals and had an assist. My stick's mesh is worn, and the helmet needs new padding. Coach says we play with a faceoff at midfield and ten players a side. I wish you'd been in the stands. Love, Cole"),
("dialogue", "\"Cradle it, don't let it fall out!\" \"Pass to the attackman.\" \"The long pole is guarding me.\" \"Then dodge, roll and shoot upper corner. The clock's running down.\" \"Man up for the extra man? Great.\""),
])
g("sumo", "sumo", ["judo", "karate", "box", "wrestle"], [
("narrative", "The two enormous men crouched in the clay ring, glaring, then charged. Their bellies collided with a slap. For a few seconds they pushed, belts gripped, until one stepped over the straw boundary. The referee's fan swept toward the winner."),
("dialogue", "\"What's the rule?\" \"First to touch the ground with anything but the soles, or step outside the ring, loses.\" \"They wear only a belt?\" \"A mawashi. And they throw salt before each bout. The top rank is yokozuna.\""),
("letter", "Dear Haru, Tokyo was incredible. We saw a tournament at the Ryogoku hall. The fighters, huge and topknotted, stomped, tossed salt and slammed into each other in under ten seconds. Tradition, ritual, a grand champion. I'm bringing you a fan. Best, Yuki"),
])
g("bridge", "bridge", ["poker", "chess", "bingo", "scrabble"], [
("narrative", "The four sat around the green table, partners facing across. After a round of bidding, spades were trump, and Edna played the dummy's hand with a smile. She took the first trick with the ace, then drew trumps and cashed her winners one by one. Contract made, with an overtrick, and her opponents sighed."),
("dialogue", "\"One no-trump.\" \"Two hearts.\" \"Pass.\" \"Double!\" \"Is that a negative double? Partner, lead the queen.\" \"North's dummy is on the table now. Declarer needs ten tricks.\""),
("notes", "Evening at the club: duplicate format, boards moved from table to table, North-South against East-West. Bidding conventions: Stayman, Blackwood. Contract, declarer, dummy, trick, trump, slam. Fifty-two cards, thirteen each. Scores compared at the end."),
])
g("fishing", "fishing|angling", ["hockey", "sail", "polo", "golf"], [
("narrative", "Before dawn he sat in the rowboat, line drifting off the stern, bobber still on the glassy lake. Then it dipped. He lifted his rod, felt the weight, and reeled steadily. A big bass thrashed at the surface before he netted it."),
("letter", "Dear Gran, Grandpa took me out on the lake for the first time. We baited hooks with worms and cast from the dock, and I caught a trout! He showed me how to tie a knot on the line. We cooked it over the fire. Your grandson, Sam"),
("notes", "Gear list: rod, reel, tackle box, lures, bait, spare hooks, net, waders. Best at dawn near the weeds. Check licence and bag limit. Fly cast for trout, trolling for pike. Catch and release the small ones. Cooler for the keepers."),
])
g("ski", "ski|skiing", ["surf", "skate", "hockey", "climb"], [
("narrative", "She pushed off from the top of the mountain, poles tucked, and carved a wide turn down the powder. The lift line shrank behind her. Moguls came fast, and she bent her knees and absorbed them with the edges of both long narrow boards."),
("dialogue", "\"Which run is this one?\" \"A black diamond, steep and icy.\" \"Where do I take the chairlift back?\" \"At the bottom, past the lodge. Keep your weight forward, poles planted, and point your tips downhill.\""),
("letter", "Dear Lena, the Alps trip was a dream. Fresh snow every morning, a gondola up to the glacier, and a long slalom run before lunch. I only fell twice. My boots still hurt, but I'd go back tomorrow. Bring wax and goggles. Love, Karl"),
])
g("box", "box|boxing", ["wrestle", "judo", "karate", "fence"], [
("narrative", "The bell rang, and the two fighters met in the center of the ring, gloves up. A jab, a cross, a hook to the body. In the ninth round he landed a right hand that sent the champion to the canvas. The referee counted to ten."),
("dialogue", "\"Keep your guard up!\" \"I'm tired.\" \"Jab, jab, uppercut. Then slip his punch and counter.\" \"The ref said break.\" \"One more round, kid, and then we'll tape your knuckles and hit the heavy bag.\""),
("notes", "Gym session: shadow work, skipping rope, heavy bag, speed bag, sparring in the ring with headgear. Three-minute rounds, one-minute rests. Weigh-in tomorrow: welterweight. Southpaw stance, footwork, knockout power. Cut man on call."),
])
g("surf", "surf|surfing", ["ski", "skate", "swim", "sail"], [
("narrative", "He paddled out past the break, sat on his board and waited. A swell rose, he flipped around, popped to his feet and rode the face of the wave as the lip curled overhead. Salt spray stung his eyes as he dropped into the barrel."),
("letter", "Dear Mia, Hawaii is amazing. The waves at the North Shore are huge, and I got up on my longboard on the first morning. A wipeout dragged me along the reef, but I'm fine. Wax your board and come join me before the tide turns. Aloha, Kai"),
("dialogue", "\"Is it a good set?\" \"Offshore wind, overhead sets, glassy.\" \"Where do I paddle?\" \"Wait in the lineup for your turn. Don't drop in on someone else. Duck-dive under the whitewater, then stand up.\""),
])
g("shooting", "shooting|marksmanship", ["fence", "polo", "box", "dart"], [
("narrative", "She exhaled slowly, steadied the barrel against her shoulder and squeezed the trigger. The clay disc burst into orange dust. At the range, ear protectors dulled the crack of each shot. A perfect twenty-five out of twenty-five."),
("notes", "Range day: safety first, gun unloaded and open until at the firing line. Ear and eye protection. Targets at fifty meters, paper bullseye with scoring rings. Rifle, pistol, shotgun. Breath control, trigger squeeze. Score each series of ten."),
("letter", "Dear Hugo, I've taken up a new hobby at the club. We stand at the line, aim at the black circle on the paper and fire ten rounds. My best was a ninety-four. The trick is to keep still and not flinch at the bang. Come and try. Yours, Anna"),
])
g("marathon", "marathon", ["sprint", "swim", "cycle", "climb"], [
("narrative", "At mile twenty, his legs turned to concrete. The crowd along the road held out cups of water and shouted names from his bib. He pressed on, counted breaths, and when the finish banner appeared at last, he ran the final stretch of the twenty-six miles in tears."),
("letter", "Dear Jo, I did it! Twenty-six point two miles through the city streets, in four hours and ten minutes. I hit the wall around mile twenty-two, but gels and the crowd carried me through. My toenails are gone. Next year I'll run faster. Cheers, Sarah"),
("notes", "Training plan: long run on Sunday, building to twenty miles. Taper in the last fortnight. Carbohydrate load the night before. Pacing: even splits. Gels every forty minutes, hydrate at aid stations. Race day: bib, chip, shoes broken in. Forty-two kilometres."),
])
g("bingo", "bingo", ["poker", "bridge", "scrabble", "roulette"], [
("narrative", "Dottie dabbed her card with a purple marker, eyes darting across the numbers as the caller announced each ball from the cage. \"B-seven. N-thirty-two.\" Then her last square on the diagonal filled in, and she shouted at the top of her lungs, waving her card above her head."),
("dialogue", "\"What's the caller's number?\" \"G-fifty-four.\" \"I need one more for a full card.\" \"Shh, listen! O-sixty-eight.\" \"That's it, that's my last one!\" \"Call it out loudly, then!\" \"Over here!\""),
("notes", "Hall night: cards with five rows of numbers, free space in the middle, daubers. Balls drawn from a rotating cage and called out. Winning patterns: line, four corners, full house. Prizes are tins of biscuits. Tea and raffle tickets during the break."),
])
g("roulette", "roulette", ["poker", "bingo", "bridge", "scrabble"], [
("narrative", "The croupier spun the wheel one way and flicked the little ivory ball the other. Chips lay stacked on red and on seventeen. The ball skipped over the pockets, clattered, and finally settled on black twenty-two. Groans went around the green felt table, and the dealer raked in the losing chips."),
("dialogue", "\"Place your bets.\" \"Everything on red.\" \"No more bets.\" \"It's a coin flip, basically.\" \"Thirty-six numbers, plus a zero. The house always has the edge.\" \"Spin it already!\""),
("letter", "Dear Pierre, Monte Carlo was dazzling. In the casino I placed one coin on my birthday number, and the little ball landed there. I won thirty-five to one! I retired before I lost it all. The wheel is a cruel mistress. Best, Etienne"),
])
g("scrabble", "scrabble", ["chess", "bridge", "poker", "bingo"], [
("narrative", "Grandma laid down seven tiles across a triple word square, spelling out Q-U-I-Z with a neat flourish. Her score jumped by forty points. Her grandson groaned, shuffling letters on his rack, and tried to make something from a pile of vowels."),
("dialogue", "\"Is 'qi' allowed?\" \"Check the dictionary.\" \"I have the Q but no U.\" \"Use two-letter words. Double letter on the corner, and a blank tile is a wild card.\" \"Three points for a Z? No, ten.\""),
("notes", "Board game: fifteen by fifteen grid, one hundred letter tiles, each with a point value. Draw seven, form words, premium squares double or triple the score. Bonus for using all seven letters. Challenge a word with the dictionary. Bag, rack, timer."),
])
g("canoe", "canoe|canoeing", ["kayak", "sail", "row", "swim"], [
("narrative", "They slid the narrow boat into the river at dawn. Kneeling, Dana pulled her single-bladed paddle through the water, her father steering from the stern. Mist hung over the bank. Ahead, rapids hissed, and they leaned into the first bend."),
("letter", "Dear Sis, we spent the week in the northern lakes, portaging between ponds with the boat flipped over our heads. Loons called at night. My arms ache from paddling, but the stars were worth it. Pack the tent and bug spray. Love, Jamie"),
("notes", "Trip kit: dry bags, life vests, single-blade paddles, spare paddle, map, tent, stove. Portage trail half a mile. Bow paddler sets the pace, stern steers with a J-stroke. Open boat, kneel low for stability. Check for rapids before entering."),
])
g("kayak", "kayak|kayaking", ["canoe", "sail", "row", "surf"], [
("narrative", "She tightened the spray skirt, gripped the double-bladed paddle and nosed her little boat into the foam. Wave after wave broke over the bow. She flicked her hips, rolled upside down and came up again, grinning, right through the whitewater."),
("dialogue", "\"Do a wet exit if you flip.\" \"And the Eskimo roll?\" \"Practice in the pool first.\" \"Which strokes?\" \"Forward, sweep, and draw. Keep your torso rotated. Sea-going folks use a rudder. Tie the bow line to the rock.\""),
("letter", "Dear Ben, I joined a sea club on the coast. We paddled out among seals, and one even followed me back to shore. My sit-in vessel is bright red. The double paddle takes some getting used to, and my shoulders burn. Come along next week. Love, Ida"),
])
g("sail", "sail|sailing", ["row", "surf", "canoe", "swim"], [
("narrative", "The skipper called \"ready about\" and the crew ducked as the boom swung over. The mainsail filled, the hull heeled, and the yacht cut across the harbor, spray flying. They trimmed the jib and leaned out over the windward rail to catch the gust."),
("notes", "Race day: course set around three buoys, wind northwest at twelve knots. Tack upwind, gybe downwind. Spinnaker for the run. Port tack gives way to starboard. Boom, rudder, keel, halyard, sheets. Start line, five-minute gun. Life jackets on."),
("dialogue", "\"Trim the main!\" \"Aye. We're luffing.\" \"Bear away a little, we need more speed.\" \"The jib sheet's tangled.\" \"Release it. Hard to starboard, then helm a-lee. Watch the boom!\" \"The mooring is ahead.\""),
])
g("row", "row|rowing", ["canoe", "kayak", "swim", "sail"], [
("narrative", "Eight of them sat in a long slim shell, oars poised above the river. At the coxswain's call, they dipped and pulled together, legs driving, backs swinging. The boat surged forward, blades flashing in unison, and the rival crew fell behind."),
("letter", "Dear Mom, the regatta was cold but thrilling. Our eight swept the Henley course, with the cox shouting over the splash. My hands are covered in blisters from the oars. The stroke seat keeps the rhythm. Please send gloves. Love, Will"),
("notes", "Erg test: two thousand meters, split time under 1:45. Catch, drive, finish, recovery. Sweep boats use one oar per rider, sculling two. Coxswain steers, stroke sets rate. Boathouse at dawn, rig the boat, wipe down the slide seats. Blades feathered."),
])
g("skate", "skate|skating", ["ski", "surf", "hockey", "swim"], [
("narrative", "Anya glided across the frozen rink, gathered speed and sprang into a triple axel, landing cleanly on one blade. The audience gasped. She spun, arms drawn in, then stretched into a graceful spiral as the music crescendoed."),
("dialogue", "\"Lace them tight.\" \"My ankles wobble.\" \"Glide, one foot, then the other. Keep your knees bent.\" \"And crossovers around the corner?\" \"Yes. When you spin, tuck your arms. The ice is fresh from the Zamboni.\""),
("letter", "Dear Tess, I took lessons at the arena this winter. I can do a three-turn and a little spin now. My blades need sharpening, and I fell on my tailbone twice. The pairs program is so beautiful. Come watch me at the show. Love, Lia"),
])
g("dart", "dart|darts", ["bowl", "pool", "squash", "golf"], [
("narrative", "Standing behind the oche, Bill lined up his throw with a steady wrist and let fly. The little feathered missile thudded into the red center of the board. The pub fell silent. His next one landed in the treble twenty, and the crowd went wild."),
("notes", "Rules: start at 501, subtract each score, finish on a double. Board numbered one to twenty, bullseye worth fifty. Three throws per turn. Stand eight feet away. Checkout combinations. Flights and barrels, a tungsten set. League night every Tuesday at the pub."),
("dialogue", "\"What do you need?\" \"One-seventy, which is treble twenty, treble twenty, bull.\" \"Nobody ever gets that.\" \"Watch me. First: sixty. Second: sixty. Third...\" \"Missed by a hair!\" \"Your round. Beer, mate.\""),
])
g("pool", "pool|billiards", ["polo", "squash", "bowl", "dart"], [
("narrative", "He chalked his cue, bent low over the green felt and sent the white ball sharply into the triangle of racked balls. They scattered. The striped eleven dropped into a corner pocket, then the stripe nine, until only the black eight remained."),
("dialogue", "\"Call your pocket.\" \"Corner, off the cushion.\" \"That's a scratch if the cue ball goes in.\" \"I'll draw it back with backspin. Kiss off the nine, bank it in.\" \"You've left yourself snookered.\" \"No, there's an angle.\""),
("notes", "Pub game, table with six pockets and felt, cue sticks, chalk, rack. Solids versus stripes, eight ball last. Break, call shots, foul on a scratch. Bridge hand, English spin, follow, draw. Bank shot off the rail. Quarters on the edge of the table to hold your turn."),
])
g("rodeo", "rodeo", ["polo", "hockey", "fishing", "golf"], [
("narrative", "The chute gate flew open and the bronc bucked wildly, twisting beneath the cowboy's grip. He held one hand high for eight long seconds before the buzzer. Dust rose as the crowd, in hats and boots, clapped and whooped from the grandstand."),
("letter", "Dear Cousin Lou, I went to my first one in Cheyenne. Bull riders got thrown, barrel racers whipped around cloverleaf turns, and a boy roped a calf in under eight seconds. I ate a funnel cake and bought a hat. Yee-haw! Your friend, Tex"),
("notes", "Events: bareback bronc, saddle bronc, bull riding, steer wrestling, tie-down roping, barrel racing. Eight-second ride, judges score the rider and animal. Clowns distract the bull. Chaps, spurs, rosin on the glove. Cowboys qualify for the finals in Las Vegas."),
])
g("swim", "swim|swimming", ["dive", "row", "surf", "sail"], [
("narrative", "At the sound of the horn, eight swimmers launched from the blocks and hit the water. Lanes frothed. Her arms windmilled through freestyle, flip turn at the wall, and a final burst of kicks. She slapped the touchpad a fingertip ahead of the rest."),
("dialogue", "\"What's your event?\" \"Two hundred butterfly.\" \"Goggles and cap on?\" \"Yes. Warm up with some laps in lane four.\" \"Remember, kick off the wall underwater, then breathe every third stroke.\" \"Splits are posted on the board.\""),
("notes", "Practice set: four hundred warm-up, ten by a hundred freestyle on 1:30, kickboard drills, pull buoy. Strokes: butterfly, backstroke, breaststroke, freestyle. Chlorine, goggles, cap. Taper before the meet. Relay start: take-off timing off the block."),
])
g("climb", "climb|climbing", ["ski", "hike", "surf", "skate"], [
("narrative", "Fingers curled into a crack in the granite, she reached for the next hold and shifted her weight onto a tiny edge for her shoe. A thousand feet of air opened beneath her. She clipped her rope into the quickdraw and chalked up again."),
("letter", "Dear Pete, I finally led my first route at the gym, a 5.10 with an overhang. My forearms are fried, and the harness chafes. The belayer was nervous, but I topped out clean. Next, outdoor crags and bolted anchors. Bring chalk. Cheers, Nora"),
("notes", "Gear: harness, helmet, rope, carabiners, quickdraws, belay device, chalk bag, shoes. Grades from 5.6 to 5.13. Lead versus top-rope. Bouldering uses crash pads, no rope. Check knots before leaving the ground. Belay commands: on belay, climbing, climb on."),
])
g("cycle", "cycle|cycling", ["run", "swim", "row", "ski"], [
("narrative", "The peloton crested the final hill, tires humming, riders hunched over their handlebars. A breakaway had a thirty-second gap, and the sprinters waited. In the last kilometer he jumped out of the saddle and crossed the line first, yellow jersey on his back."),
("dialogue", "\"What gear are you in?\" \"The big ring, light cadence.\" \"Draft behind me until the corner.\" \"Then it's a climb to the summit.\" \"Clip in, tighten your helmet, and keep your chain oiled.\" \"The Tour is three weeks, mind.\""),
("letter", "Dear Louis, the weekend ride was glorious. Eighty miles of country roads, twenty on gravel, and a flat tire I fixed in five minutes. My legs are jelly. I bought lycra shorts and clipless pedals. Join the club next Saturday. Cheers, Marc"),
])
g("fence", "fence|fencing", ["box", "judo", "karate", "polo"], [
("narrative", "The two masked figures saluted with their slender blades, then lunged and parried across the narrow strip. A flick of the wrist, a riposte, and the scoring light flashed. \"Touché,\" she said, lifting her mask to the cheering crowd."),
("letter", "Dear Raphael, I now wear a white jacket and a wire-meshed mask on Tuesdays. The foil is light, the footwork quick: advance, retreat, lunge. My coach says the epee is harder. Points are scored when your blade tip touches. En garde! Love, Colette"),
("dialogue", "\"Prêt?\" \"En garde.\" \"Allez!\" \"A parry, riposte.\" \"The right of way goes to the attacker.\" \"Sabre or foil?\" \"Foil, only the torso counts. Plug in the body cord and test the lamé.\""),
])
g("wrestle", "wrestle|wrestling", ["judo", "box", "sumo", "karate"], [
("narrative", "The two teenagers circled on the mat, hands out. He shot in low, grabbed both legs and drove his opponent down. A roll, a half-nelson, and the referee's palm slapped the mat three times. Pinned in the second period."),
("notes", "Team practice: stance, takedown drills, escapes, cradles, riding. Weight classes, weigh-in an hour before. Singlet, headgear, mat. Points for takedowns, reversals, near falls. Fall means shoulders held to the mat. Three periods of two minutes."),
("dialogue", "\"Single leg or double?\" \"Whichever's open. Then you work for a pin.\" \"Don't let him sprawl.\" \"Sprawl and spin behind.\" \"Escape point!\" \"Coach, I'm cutting five pounds to make weight.\" \"Don't starve. Eat and sleep.\""),
])
g("curl", "curl|curling", ["hockey", "skate", "ski", "polo"], [
("narrative", "The stone, polished granite with a handle, slid down the sheet of ice toward the target rings. Two teammates swept furiously in front of it with brooms, and it curved gently to stop dead on the button. The skip raised a fist."),
("dialogue", "\"Hurry hard!\" \"Sweep!\" \"Whoa, off!\" \"It's heavy, we'll overshoot the house.\" \"Last stone of the end. Hammer to us.\" \"Then draw to the four-foot.\" \"Skip's calling a guard first.\""),
("letter", "Dear Fiona, we had a bonspiel at the local rink. My sliding delivery was wobbly, but I managed a takeout and knocked their stone out of the rings. The brooms are fun and the tea after is better. Come and join our team. Love, Moira"),
])
# a few extra distinct golds not needed; exactly 40 above?
rows = []
forms = {}
for gold, (acc, dis, rs) in D.items():
    for i, (form, text) in enumerate(rs):
        rows.append({"gold": gold, "accept": acc, "text": text, "probe": P[(len(rows)) % 3], "form": form, "distractors": dis})
print(len(D), len(rows))
import os
os.makedirs("data/e92/raw", exist_ok=True)
with open("data/e92/raw/sport.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
