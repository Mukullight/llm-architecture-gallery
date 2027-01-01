// Timings (seconds), teleprinter traffic, captions. Quotations are from Turing (1950).
export const END=226;
export const MSG={
  hair:{t:66.6,who:'C',cps:12,text:'WILL X PLEASE TELL ME THE LENGTH OF HIS OR HER HAIR?'},
  lie:{t:81.2,who:'X',cps:13,text:'MY HAIR IS SHINGLED, AND THE LONGEST STRANDS ARE ABOUT NINE INCHES LONG.'},
  truth:{t:94.2,who:'Y',cps:12,text:"I AM THE WOMAN, DON'T LISTEN TO HIM!"},
  sonnet:{t:121.6,who:'C',cps:13,text:'PLEASE WRITE ME A SONNET ON THE SUBJECT OF THE FORTH BRIDGE.'},
  poetry:{t:128.9,who:'X',cps:15,text:'COUNT ME OUT ON THIS ONE. I NEVER COULD WRITE POETRY.'},
  sum:{t:136,who:'C',cps:9,text:'ADD 34957 TO 70764.'},
  wrong:{t:147,who:'X',cps:4.5,text:'105621.'},
  think:{t:199,who:'C',cps:8,text:'ARE YOU THINKING?'},
  you:{t:207,who:'X',cps:3.6,text:'ARE YOU?'} };
const n=(a,b,x,at='bl')=>({a,b,x,at,k:'n'}), q=(a,b,x,at='bl')=>({a,b,x,at,k:'q'});
export const CAPS=[
  {a:3,b:8.6,x:'Can machines think?',at:'title',k:'t'},
  n(10.2,13.4,'It is late, and this is an idea I have always wanted to talk about.'),
  n(13.8,16.8,'It starts with the war, and with the people who cracked the German codes.'),
  n(18,24.6,'Alan Turing was one of them. You may know him from a film, nominated for eight Oscars, called The Imitation Game.','bl'),
  n(26.4,33.4,'The name was his. It came from an essay he published in 1950.','tl'),
  n(43.8,46.2,'To answer it, he described a game for three people.','tr'),
  n(46.6,49.2,'C asks the questions.','tr'),
  n(51.2,54.2,'In another room sits a man, A.','bl'), n(55.2,59,'With him is a woman, B.','bl'),
  n(60.4,65.8,'C can’t see them or hear them. Every word goes by teleprinter, and C knows them only as X and Y. Which is the man?','bc'),
  n(75.8,80.4,'A wants C to choose wrongly. So A lies.','tl'),
  n(89.2,93.6,'B wants C to choose rightly. So B tells the truth.','tr'),
  n(99.4,104,'It does no good. A can type the same thing.','tl'),
  n(104.8,108,'Then Turing changes one thing.','bl'),
  q(111,116,'What will happen when a machine takes the part of A in this game?','tr'),
  n(139,142.2,'Thirty seconds pass.','bl'),
  n(149.2,151.8,'The right answer is 105,721.','bl'),
  q(152.2,157.8,'It would deliberately introduce mistakes in a manner calculated to confuse the interrogator.','tl'),
  n(159.4,163.8,'This is the part I find sinister. Not that a machine might think.','bc'),
  n(164.2,167.8,'That something not alive might feel.','bc'),
  n(168.8,173,'But I can’t prove that you feel anything, either. Turing had an answer for that.','tl'),
  q(173.8,179.4,'It is usual to have the polite convention that everyone thinks.','tl'),
  n(181,189.2,'In 2025 a model called GPT-4.5 played the game, told to act like a person. Judges took it for the human 73% of the time.','bc'),
  n(190,197.4,'Now I read Anthropic’s posts on the J-space and global workspace theory, and it no longer feels like a game.','bc'),
  {a:212.4,b:218.8,x:'We can only see a short distance ahead, but we can see plenty there that needs to be done.',at:'mid',k:'q'},
  {a:219.6,b:225.4,x:'The Imitation Game|After A. M. Turing, “Computing Machinery and Intelligence”, Mind, October 1950',at:'mid',k:'c'} ];
