const ToJyutping = require('to-jyutping');

function getCharacterPronunciations(characters) {
    const result = {};
    for (const character of characters) {
        if (typeof character !== 'string' || Array.from(character).length !== 1) continue;
        const candidates = ToJyutping.getJyutpingCandidates(character);
        const match = candidates.find(([candidate]) => candidate === character);
        result[character] = match ? match[1] : [];
    }
    return result;
}

function suggestJyutping(text) {
    const readings = ToJyutping.getJyutpingList(text);
    const syllables = [];
    const unresolvedCharacters = [];
    for (const [character, reading] of readings) {
        if (reading) {
            syllables.push(reading);
        } else if (/^\p{Script=Han}$/u.test(character)) {
            unresolvedCharacters.push(character);
        }
    }
    return {
        jyutping: syllables.join(' '),
        unresolvedCharacters
    };
}

if (require.main === module) {
    let input = '';
    process.stdin.setEncoding('utf8');
    process.stdin.on('data', chunk => { input += chunk; });
    process.stdin.on('end', () => {
        try {
            const request = JSON.parse(input);
            const result = Array.isArray(request)
                ? getCharacterPronunciations(request)
                : typeof request?.text === 'string'
                    ? suggestJyutping(request.text)
                    : null;
            if (!result) throw new Error('Invalid Jyutping request.');
            process.stdout.write(JSON.stringify(result));
        } catch (error) {
            console.error(error.message);
            process.exitCode = 1;
        }
    });
}

module.exports = { getCharacterPronunciations, suggestJyutping };
