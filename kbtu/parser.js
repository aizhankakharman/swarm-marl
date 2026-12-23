// ---------------- understanding a command (English, Kazakh, also Russian words)
// speech recognition often drops Kazakh letters (ү -> у, і -> и ...), so we compare words in a simple form
const plain = t => t.toLowerCase().replace(/ё/g, 'е').replace(/[үұ]/g, 'у').replace(/і/g, 'и').replace(/(?<=[а-я])i|i(?=[а-я])/g, 'и').replace(/ө/g, 'о').replace(/қ/g, 'к')
  .replace(/ғ/g, 'г').replace(/ң/g, 'н').replace(/ә/g, 'а').replace(/һ/g, 'х').replace(/ы/g, 'и');
const NUMS = [   // word stem, value (Kazakh and Russian, in the simple form)
  ['жиырма',20],['отыз',30],['кырык',40],['елу',50],['алпыс',60],['жетпис',70],['сексен',80],['токсан',90],['жуз',100],
  ['бир',1],['еки',2],['уш',3],['торт',4],['бес',5],['алти',6],['жети',7],['сегиз',8],['тогиз',9],['он',10],
  ['двадцат',20],['тридцат',30],['сорок',40],['пятьдесят',50],['шестьдесят',60],['семьдесят',70],['восемьдесят',80],['девяност',90],
  ['сто',100],['двест',200],['трист',300],['четырест',400],['пятьсот',500],
  ['один',1],['одна',1],['два',2],['три',3],['четыр',4],['пят',5],['шест',6],['сем',7],['восем',8],['девят',9],['десят',10],
  ['одиннадцат',11],['двенадцат',12],['тринадцат',13],['четырнадцат',14],['пятнадцат',15],['шестнадцат',16],['семнадцат',17],['восемнадцат',18],['девятнадцат',19],
];
const ORD = [['бириншы',1],['биринши',1],['екинши',2],['ушинши',3],['тортинши',4],['перв',1],['втор',2],['трет',3],['четверт',4]];
const EN_NUM = {zero:0,oh:0,one:1,won:1,two:2,three:3,four:4,five:5,six:6,seven:7,eight:8,nine:9,ten:10,eleven:11,twelve:12,thirteen:13,fourteen:14,
  fifteen:15,sixteen:16,seventeen:17,eighteen:18,nineteen:19,twenty:20,thirty:30,forty:40,fifty:50,sixty:60,seventy:70,eighty:80,ninety:90,hundred:100};
const EN_ORD = {first:1,second:2,third:3,fourth:4,forth:4};
const ROBOT_WORD = /^(робот|robot|robert|roberto|robo|rob|робот)/;
const NEAR_ROBOT = {to:2, too:2, tree:3, free:3, for:4, fore:4, won:1};   // what recognizers hear after "robot"
const PLACE_WORDS = [[/лобби|фойе|кирберис|кириберис|холл|вестибюл|lobby|entrance|foyer|hall/,'lobby'],
                     [/туалет|туалет|дарет|ажет|toilet|restroom|bathroom|wc|washroom|loo/,'toilet']];

function numOf(tok){
  if (/^\d+/.test(tok)) return +tok.match(/^\d+/)[0];
  if (tok in EN_NUM) return EN_NUM[tok];
  for (const [s, v] of ORD) if (tok.startsWith(s)) return null;
  for (const [s, v] of NUMS) if (tok.startsWith(s)) { if (s === 'он' && tok.length > 4) return null; if (s === 'сем' && tok.startsWith('семьдес')) continue; return v; }
  return null;
}
function readNumber(toks){
  const vals = toks.map(numOf);
  for (let i = 0; i + 2 < vals.length; i++)                     // "three eight eight" or "3 8 8"
    if ([0, 1, 2].every(k => vals[i + k] !== null && vals[i + k] < 10)) return vals[i] * 100 + vals[i + 1] * 10 + vals[i + 2];
  for (let i = 0; i + 1 < vals.length; i++) {                   // "three eighty eight", "three twenty one", "three ten"
    const a = vals[i], b = vals[i + 1];
    if (a !== null && a >= 1 && a < 10 && b !== null && b >= 10 && b < 100 && vals[i - 1] == null) {
      const c = vals[i + 2]; return a * 100 + b + (b % 10 === 0 && b >= 20 && c !== null && c < 10 ? c : 0);
    }
  }
  let best = null, total = 0, cur = 0, inNum = false;            // "three hundred eighty eight", "уш жуз сексен сегиз"
  const flush = () => { const n = total + cur; if (inNum && (best === null || n > best)) best = n; total = 0; cur = 0; inNum = false; };
  for (const v of vals) {
    if (v === null) { flush(); continue; }
    inNum = true;
    if (v === 100) { total += (cur || 1) * 100; cur = 0; }
    else if (v >= 200) { total += v; cur = 0; }
    else cur += v;
  }
  flush(); return best;
}
function parse(text){
  const t = plain(text).replace(/[.,!?;:«»“”"']/g, ' ').replace(/-/g, ' ').replace(/\bno\.?\s*/g, '');
  let toks = t.split(/\s+/).filter(Boolean).filter(w => !['and', 'number', 'room', 'the', 'и', 'номер', 'аудитория', 'аудиторияга', 'кабинет'].includes(w));
  let robots = null, action = 'go', dest = null;
  if (/барлик|барлиг|(^|\s)бари|all\b|everyone|everybody|(^|\s)все(\s|$)|(^|\s)всем/.test(t)) robots = [0, 1, 2, 3];
  for (let i = 0; i < toks.length && !robots; i++) {
    const tk = toks[i];
    for (const [s, v] of ORD) if (tk.startsWith(s)) robots = [v - 1];
    if (tk in EN_ORD) robots = [EN_ORD[tk] - 1];
    if (robots) { toks.splice(i, 1); break; }
    if (ROBOT_WORD.test(tk)) {
      for (const j of [i + 1, i - 1]) {
        if (j < 0 || j >= toks.length) continue;
        let v = numOf(toks[j]); if (v === null && j === i + 1 && toks[j] in NEAR_ROBOT) v = NEAR_ROBOT[toks[j]];
        if (v !== null && v >= 1 && v <= 4) { robots = [v - 1]; toks.splice(Math.min(i, j), 2); break; }
      }
      if (robots) break;
    }
  }
  if (!robots && /роботтар|роботы|robots/.test(t)) robots = [0, 1, 2, 3];
  if (/токта|stop|halt|wait|стоп|стой|остановись/.test(t)) action = 'stop';
  else if (/кайт|орнин|орна|уйге|home|base|go back|come back|домой|назад|вернись|вернитесь/.test(t)) action = 'home';
  if (action === 'go') {
    for (const [re, name] of PLACE_WORDS) if (re.test(t)) dest = name;
    if (!dest) { const n = readNumber(toks.filter(x => !ROBOT_WORD.test(x))); if (n !== null) dest = String(n); }
  }
  return { robots, action, dest };
}
