use bitcoin::hashes::Hash;
use bitcoin::hashes::hash160;
use bitcoin::hashes::ripemd160;
use bitcoin::hashes::sha1;
use bitcoin::hashes::sha256;
use bitcoin::hashes::sha256d;
use bitcoin::taproot::TapLeafHash;

use crate::Result;
use crate::ScriptError;
use crate::deferred::Bytes;
use crate::deferred::Candidate;
use crate::deferred::Value;
use crate::deferred::Work;
use crate::deferred::truth;
use crate::flags;
use crate::signing::Signing;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SigVersion {
    Base,
    WitnessV0,
    Tapscript,
}

pub(crate) fn instruction<'a>(script: &'a [u8], pc: &mut usize) -> Result<(u8, Option<&'a [u8]>)> {
    let opcode = *script.get(*pc).ok_or(ScriptError::Rule("BAD_OPCODE"))?;
    *pc += 1;
    let length = match opcode {
        0..=75 => usize::from(opcode),
        76..=78 => {
            let width = 1 << (opcode - 76);
            let bytes = script
                .get(*pc..*pc + width)
                .ok_or(ScriptError::Rule("BAD_OPCODE"))?;
            *pc += width;
            let mut length = 0usize;
            for (index, byte) in bytes.iter().enumerate() {
                length |= usize::from(*byte) << (8 * index);
            }
            length
        }
        _ => return Ok((opcode, None)),
    };
    if length > script.len() - *pc {
        return Err(ScriptError::Rule("BAD_OPCODE"));
    }
    let data = &script[*pc..*pc + length];
    *pc += length;
    Ok((opcode, Some(data)))
}

pub(crate) fn push_data(data: &[u8]) -> Vec<u8> {
    let mut result = Vec::with_capacity(data.len() + 5);
    match data.len() {
        0..=75 => result.push(data.len() as u8),
        76..=255 => result.extend_from_slice(&[76, data.len() as u8]),
        256..=65535 => {
            result.push(77);
            result.extend_from_slice(&(data.len() as u16).to_le_bytes());
        }
        _ => {
            result.push(78);
            result.extend_from_slice(&(data.len() as u32).to_le_bytes());
        }
    }
    result.extend_from_slice(data);
    result
}

pub(crate) fn push_only(script: &[u8]) -> bool {
    let mut pc = 0;
    while pc < script.len() {
        match instruction(script, &mut pc) {
            Ok((opcode, _)) if opcode <= 96 => {}
            _ => return false,
        }
    }
    true
}

fn minimal_push(opcode: u8, data: &[u8]) -> bool {
    match data {
        [] => opcode == 0,
        [1..=16] | [0x81] => false,
        _ if data.len() <= 75 => usize::from(opcode) == data.len(),
        _ if data.len() <= 255 => opcode == 76,
        _ if data.len() <= 65535 => opcode == 77,
        _ => true,
    }
}

pub(crate) fn op_success(opcode: u8) -> bool {
    matches!(opcode, 80 | 98 | 126..=129 | 131..=134 | 137..=138 | 141..=142 | 149..=153 | 187..=254)
}

fn disabled(opcode: u8) -> bool {
    matches!(opcode, 126..=129 | 131..=134 | 141..=142 | 149..=153)
}

pub(crate) fn script_number(bytes: &[u8], max: usize, minimal: bool) -> Result<i64> {
    if bytes.len() > max {
        return Err(ScriptError::Rule("SCRIPTNUM_OVERFLOW"));
    }
    if minimal
        && !bytes.is_empty()
        && bytes[bytes.len() - 1] & 0x7f == 0
        && (bytes.len() == 1 || bytes[bytes.len() - 2] & 0x80 == 0)
    {
        return Err(ScriptError::Rule("MINIMALDATA"));
    }
    let mut number = 0i64;
    for (index, byte) in bytes.iter().enumerate() {
        number |= i64::from(*byte) << (index * 8);
    }
    if bytes.last().is_some_and(|byte| byte & 0x80 != 0) {
        number &= !(0x80i64 << (8 * (bytes.len() - 1)));
        number = -number;
    }
    Ok(number)
}

pub(crate) fn find_delete(script: &[u8], needle: &[u8]) -> (Vec<u8>, bool) {
    let mut result = Vec::with_capacity(script.len());
    let mut pc = 0;
    let mut copied = 0;
    let mut found = false;
    while pc < script.len() {
        if script[pc..].starts_with(needle) {
            result.extend_from_slice(&script[copied..pc]);
            while script[pc..].starts_with(needle) {
                pc += needle.len();
                found = true;
            }
            copied = pc;
        }
        if pc == script.len() || instruction(script, &mut pc).is_err() {
            break;
        }
    }
    result.extend_from_slice(&script[copied..]);
    (result, found)
}

#[derive(Default)]
struct Conditions {
    depth: usize,
    first_false: Option<usize>,
}

impl Conditions {
    fn active(&self) -> bool {
        self.first_false.is_none()
    }
    fn push(&mut self, value: bool) {
        if !value && self.first_false.is_none() {
            self.first_false = Some(self.depth);
        }
        self.depth += 1;
    }
    fn pop(&mut self) -> Result<()> {
        if self.depth == 0 {
            return Err(ScriptError::Rule("UNBALANCED_CONDITIONAL"));
        }
        self.depth -= 1;
        if self.first_false == Some(self.depth) {
            self.first_false = None;
        }
        Ok(())
    }
    fn toggle(&mut self) -> Result<()> {
        if self.depth == 0 {
            return Err(ScriptError::Rule("UNBALANCED_CONDITIONAL"));
        }
        if self.first_false.is_none() {
            self.first_false = Some(self.depth - 1);
        } else if self.first_false == Some(self.depth - 1) {
            self.first_false = None;
        }
        Ok(())
    }
}

pub(crate) struct Interpreter<'a, 'tx, 'backend> {
    pub(crate) signing: &'a mut Signing<'tx>,
    pub(crate) work: &'a mut Work<'backend>,
    pub(crate) input: usize,
    pub(crate) version: SigVersion,
    pub(crate) annex: Option<&'tx [u8]>,
    pub(crate) leaf: Option<TapLeafHash>,
    pub(crate) budget: i64,
}

impl Interpreter<'_, '_, '_> {
    fn pop_bytes(&mut self, stack: &mut Vec<Value>) -> Result<Bytes> {
        self.work.materialize(pop(stack)?)
    }

    fn pop_number(&mut self, stack: &mut Vec<Value>) -> Result<i64> {
        let bytes = self.pop_bytes(stack)?;
        script_number(
            bytes.as_slice(),
            4,
            self.signing.flags & flags::MINIMALDATA != 0,
        )
    }

    fn checksig(
        &mut self,
        signature: &[u8],
        key: &[u8],
        script_code: &[u8],
        separator: u32,
    ) -> Result<Value> {
        if self.version == SigVersion::Tapscript {
            if !signature.is_empty() {
                self.budget -= 50;
                if self.budget < 0 {
                    return Err(ScriptError::Rule("TAPSCRIPT_VALIDATION_WEIGHT"));
                }
            }
            if key.is_empty() {
                return Err(ScriptError::Rule("TAPSCRIPT_EMPTY_PUBKEY"));
            }
            if key.len() != 32 {
                if self.signing.flags & flags::DISCOURAGE_UPGRADABLE_PUBKEYTYPE != 0 {
                    return Err(ScriptError::Rule("DISCOURAGE_UPGRADABLE_PUBKEYTYPE"));
                }
                return Ok(Value::number(i64::from(!signature.is_empty())));
            }
            if signature.is_empty() {
                return Ok(Value::number(0));
            }
            let leaf = self.leaf.ok_or(ScriptError::Rule("MISSING_TAPLEAF"))?;
            let result = self.signing.schnorr(
                self.input,
                signature,
                key,
                self.annex,
                Some((leaf, separator)),
                self.work,
            )?;
            // A nonempty failing Schnorr check aborts tapscript even if its
            // stack result is later discarded or used in an inactive branch.
            self.work.require(result.clone())?;
            return Ok(result);
        }
        let cleaned;
        let script_code = if self.version == SigVersion::Base {
            let (script, found) = find_delete(script_code, &push_data(signature));
            if found && self.signing.flags & flags::CONST_SCRIPTCODE != 0 {
                return Err(ScriptError::Rule("SIG_FINDANDDELETE"));
            }
            cleaned = script;
            &cleaned
        } else {
            script_code
        };
        let prepared = self
            .signing
            .prepare_ecdsa(self.input, signature, script_code, self.version);
        let key = self.signing.prepare_key(key, self.version);
        let result = match Signing::candidate(prepared, key, self.work) {
            Candidate::Constant(value) => Value::number(i64::from(value)),
            Candidate::Check(id) => Value::Deferred(id),
            Candidate::EncodingError(error) => return Err(ScriptError::Rule(error)),
        };
        if self.signing.flags & flags::NULLFAIL != 0 && !signature.is_empty() {
            self.work.require(result.clone())?;
        }
        Ok(result)
    }

    fn multisig(
        &mut self,
        stack: &mut Vec<Value>,
        script_code: &[u8],
        operations: &mut usize,
    ) -> Result<Value> {
        if self.version == SigVersion::Tapscript {
            return Err(ScriptError::Rule("TAPSCRIPT_CHECKMULTISIG"));
        }
        let key_count = self.pop_number(stack)?;
        if !(0..=20).contains(&key_count) {
            return Err(ScriptError::Rule("PUBKEY_COUNT"));
        }
        let key_count = key_count as usize;
        *operations += key_count;
        if *operations > 201 {
            return Err(ScriptError::Rule("OP_COUNT"));
        }
        need(stack, key_count + 1)?;
        let mut keys = Vec::with_capacity(key_count);
        for _ in 0..key_count {
            let key = self.pop_bytes(stack)?;
            keys.push(self.signing.prepare_key(key.as_slice(), self.version));
        }
        let sig_count = self.pop_number(stack)?;
        if sig_count < 0 || sig_count as usize > key_count {
            return Err(ScriptError::Rule("SIG_COUNT"));
        }
        need(stack, sig_count as usize + 1)?;
        let mut signatures = Vec::with_capacity(sig_count as usize);
        for _ in 0..sig_count {
            signatures.push(self.pop_bytes(stack)?);
        }
        let dummy = pop(stack)?;
        if self.signing.flags & flags::NULLDUMMY != 0
            && !self.work.materialize(dummy)?.as_slice().is_empty()
        {
            return Err(ScriptError::Rule("SIG_NULLDUMMY"));
        }
        let mut cleaned = script_code.to_vec();
        if self.version == SigVersion::Base {
            for signature in &signatures {
                let (script, found) = find_delete(&cleaned, &push_data(signature.as_slice()));
                if found && self.signing.flags & flags::CONST_SCRIPTCODE != 0 {
                    return Err(ScriptError::Rule("SIG_FINDANDDELETE"));
                }
                cleaned = script;
            }
        }
        let mut candidates = Vec::with_capacity(signatures.len());
        for signature in &signatures {
            let signature = self.signing.prepare_ecdsa(
                self.input,
                signature.as_slice(),
                &cleaned,
                self.version,
            );
            let row = keys
                .iter()
                .map(|key| Signing::candidate(signature, *key, self.work))
                .collect();
            candidates.push(row);
        }
        let nullfail = self.signing.flags & flags::NULLFAIL != 0
            && signatures.iter().any(|sig| !sig.as_slice().is_empty());
        Ok(self.work.multisig(candidates, key_count, nullfail))
    }

    pub(crate) fn execute(&mut self, script: &[u8], stack: &mut Vec<Value>) -> Result<()> {
        if self.version != SigVersion::Tapscript && script.len() > 10_000 {
            return Err(ScriptError::Rule("SCRIPT_SIZE"));
        }
        let mut pc = 0;
        let mut code_start = 0;
        let mut separator = u32::MAX;
        let mut position = 0u32;
        let mut operations = 0usize;
        let mut conditions = Conditions::default();
        let mut alt = Vec::new();
        while pc < script.len() {
            let (opcode, pushed) = instruction(script, &mut pc)?;
            if pushed.is_some_and(|bytes| bytes.len() > 520) {
                return Err(ScriptError::Rule("PUSH_SIZE"));
            }
            if self.version != SigVersion::Tapscript && opcode > 96 {
                operations += 1;
                if operations > 201 {
                    return Err(ScriptError::Rule("OP_COUNT"));
                }
            }
            if disabled(opcode) {
                return Err(ScriptError::Rule("DISABLED_OPCODE"));
            }
            if opcode == 171
                && self.version == SigVersion::Base
                && self.signing.flags & flags::CONST_SCRIPTCODE != 0
            {
                return Err(ScriptError::Rule("OP_CODESEPARATOR"));
            }
            let active = conditions.active();
            if let (true, Some(bytes)) = (active, pushed) {
                if self.signing.flags & flags::MINIMALDATA != 0 && !minimal_push(opcode, bytes) {
                    return Err(ScriptError::Rule("MINIMALDATA"));
                }
                stack.push(Value::bytes(bytes));
            } else if active || (99..=104).contains(&opcode) {
                match opcode {
                    79 => stack.push(Value::number(-1)),
                    81..=96 => stack.push(Value::number(i64::from(opcode - 80))),
                    97 => {}
                    99 | 100 => {
                        let mut selected = false;
                        if active {
                            let bytes = self.pop_bytes(stack)?;
                            let bytes = bytes.as_slice();
                            if (self.version == SigVersion::Tapscript
                                || (self.version == SigVersion::WitnessV0
                                    && self.signing.flags & flags::MINIMALIF != 0))
                                && !bytes.is_empty()
                                && bytes != [1]
                            {
                                return Err(ScriptError::Rule("MINIMALIF"));
                            }
                            selected = truth(bytes) ^ (opcode == 100);
                        }
                        conditions.push(selected);
                    }
                    103 => conditions.toggle()?,
                    104 => conditions.pop()?,
                    105 => self.work.require(pop(stack)?)?,
                    106 => return Err(ScriptError::Rule("OP_RETURN")),
                    107 => alt.push(pop(stack)?),
                    108 => stack.push(
                        alt.pop()
                            .ok_or(ScriptError::Rule("INVALID_ALTSTACK_OPERATION"))?,
                    ),
                    109 => {
                        need(stack, 2)?;
                        stack.truncate(stack.len() - 2);
                    }
                    110..=112 => {
                        let count = if opcode == 111 { 3 } else { 2 };
                        let depth = if opcode == 112 { 4 } else { count };
                        need(stack, depth)?;
                        let start = stack.len() - depth;
                        for index in start..start + count {
                            stack.push(stack[index].clone());
                        }
                    }
                    113 => {
                        need(stack, 6)?;
                        let start = stack.len() - 6;
                        stack[start..].rotate_left(2);
                    }
                    114 => {
                        need(stack, 4)?;
                        let start = stack.len() - 4;
                        stack[start..].rotate_left(2);
                    }
                    115 => {
                        let value = top(stack)?.clone();
                        if truth(self.work.materialize(value.clone())?.as_slice()) {
                            stack.push(value);
                        }
                    }
                    116 => stack.push(Value::number(stack.len() as i64)),
                    117 => {
                        pop(stack)?;
                    }
                    118 => stack.push(top(stack)?.clone()),
                    119 => {
                        need(stack, 2)?;
                        stack.remove(stack.len() - 2);
                    }
                    120 => {
                        need(stack, 2)?;
                        stack.push(stack[stack.len() - 2].clone());
                    }
                    121 | 122 => {
                        need(stack, 2)?;
                        let index = self.pop_number(stack)?;
                        if index < 0 || index as usize >= stack.len() {
                            return Err(ScriptError::Rule("INVALID_STACK_OPERATION"));
                        }
                        let index = stack.len() - 1 - index as usize;
                        let value = if opcode == 122 {
                            stack.remove(index)
                        } else {
                            stack[index].clone()
                        };
                        stack.push(value);
                    }
                    123 => {
                        need(stack, 3)?;
                        let start = stack.len() - 3;
                        stack[start..].rotate_left(1);
                    }
                    124 => {
                        need(stack, 2)?;
                        let end = stack.len();
                        stack.swap(end - 1, end - 2);
                    }
                    125 => {
                        need(stack, 2)?;
                        stack.insert(stack.len() - 2, top(stack)?.clone());
                    }
                    130 => {
                        let bytes = self.work.materialize(top(stack)?.clone())?;
                        stack.push(Value::number(bytes.as_slice().len() as i64));
                    }
                    135 | 136 => {
                        let right = self.pop_bytes(stack)?;
                        let left = self.pop_bytes(stack)?;
                        let equal = Value::number(i64::from(left.as_slice() == right.as_slice()));
                        if opcode == 136 {
                            self.work.require(equal)?;
                        } else {
                            stack.push(equal);
                        }
                    }
                    139 | 140 | 143..=146 => {
                        let number = self.pop_number(stack)?;
                        let number = match opcode {
                            139 => number + 1,
                            140 => number - 1,
                            143 => -number,
                            144 => number.abs(),
                            145 => i64::from(number == 0),
                            _ => i64::from(number != 0),
                        };
                        stack.push(Value::number(number));
                    }
                    147 | 148 | 154..=164 => {
                        let right = self.pop_number(stack)?;
                        let left = self.pop_number(stack)?;
                        let result = match opcode {
                            147 => left + right,
                            148 => left - right,
                            154 => i64::from(left != 0 && right != 0),
                            155 => i64::from(left != 0 || right != 0),
                            156 | 157 => i64::from(left == right),
                            158 => i64::from(left != right),
                            159 => i64::from(left < right),
                            160 => i64::from(left > right),
                            161 => i64::from(left <= right),
                            162 => i64::from(left >= right),
                            163 => left.min(right),
                            _ => left.max(right),
                        };
                        if opcode == 157 {
                            self.work.require(Value::number(result))?;
                        } else {
                            stack.push(Value::number(result));
                        }
                    }
                    165 => {
                        let maximum = self.pop_number(stack)?;
                        let minimum = self.pop_number(stack)?;
                        let value = self.pop_number(stack)?;
                        stack.push(Value::number(i64::from(
                            minimum <= value && value < maximum,
                        )));
                    }
                    166..=170 => {
                        let bytes = self.pop_bytes(stack)?;
                        let bytes = bytes.as_slice();
                        let hash = match opcode {
                            166 => Value::bytes(ripemd160::Hash::hash(bytes).as_byte_array()),
                            167 => Value::bytes(sha1::Hash::hash(bytes).as_byte_array()),
                            168 => Value::bytes(sha256::Hash::hash(bytes).as_byte_array()),
                            169 => Value::bytes(hash160::Hash::hash(bytes).as_byte_array()),
                            _ => Value::bytes(sha256d::Hash::hash(bytes).as_byte_array()),
                        };
                        stack.push(hash);
                    }
                    171 => {
                        code_start = pc;
                        separator = position;
                    }
                    172 | 173 | 186 => {
                        if opcode == 186 && self.version != SigVersion::Tapscript {
                            return Err(ScriptError::Rule("BAD_OPCODE"));
                        }
                        let key = self.pop_bytes(stack)?;
                        let number = if opcode == 186 {
                            self.pop_number(stack)?
                        } else {
                            0
                        };
                        let signature = self.pop_bytes(stack)?;
                        let result = self.checksig(
                            signature.as_slice(),
                            key.as_slice(),
                            &script[code_start..],
                            separator,
                        )?;
                        if opcode == 173 {
                            self.work.require(result)?;
                        } else if opcode == 186 {
                            let verified = truth(self.work.materialize(result)?.as_slice());
                            stack.push(Value::number(number + i64::from(verified)));
                        } else {
                            stack.push(result);
                        }
                    }
                    174 | 175 => {
                        let result =
                            self.multisig(stack, &script[code_start..], &mut operations)?;
                        if opcode == 175 {
                            self.work.require(result)?;
                        } else {
                            stack.push(result);
                        }
                    }
                    177 | 178 => {
                        let flag = if opcode == 177 {
                            flags::CHECKLOCKTIMEVERIFY
                        } else {
                            flags::CHECKSEQUENCEVERIFY
                        };
                        if self.signing.flags & flag != 0 {
                            let bytes = self.work.materialize(top(stack)?.clone())?;
                            let argument = script_number(
                                bytes.as_slice(),
                                5,
                                self.signing.flags & flags::MINIMALDATA != 0,
                            )?;
                            if argument < 0 {
                                return Err(ScriptError::Rule("NEGATIVE_LOCKTIME"));
                            }
                            let sequence = self.signing.tx.input[self.input]
                                .sequence
                                .to_consensus_u32();
                            if opcode == 177 {
                                let lock = i64::from(self.signing.tx.lock_time.to_consensus_u32());
                                if (argument < 500_000_000) != (lock < 500_000_000)
                                    || argument > lock
                                    || sequence == u32::MAX
                                {
                                    return Err(ScriptError::Rule("UNSATISFIED_LOCKTIME"));
                                }
                            } else if argument & (1 << 31) == 0 {
                                let mask = (1 << 22) | 0xffff;
                                let expected = argument & mask;
                                let actual = i64::from(sequence) & mask;
                                // Core treats the serialized version as an unsigned 32-bit value.
                                if (self.signing.tx.version.0 as u32) < 2
                                    || sequence & (1 << 31) != 0
                                    || (expected & (1 << 22)) != (actual & (1 << 22))
                                    || expected > actual
                                {
                                    return Err(ScriptError::Rule("UNSATISFIED_LOCKTIME"));
                                }
                            }
                        }
                    }
                    176 | 179..=185 => {
                        if self.signing.flags & flags::DISCOURAGE_UPGRADABLE_NOPS != 0 {
                            return Err(ScriptError::Rule("DISCOURAGE_UPGRADABLE_NOPS"));
                        }
                    }
                    _ => return Err(ScriptError::Rule("BAD_OPCODE")),
                }
            }
            if stack.len() + alt.len() > 1000 {
                return Err(ScriptError::Rule("STACK_SIZE"));
            }
            position += 1;
        }
        if conditions.depth != 0 {
            return Err(ScriptError::Rule("UNBALANCED_CONDITIONAL"));
        }
        Ok(())
    }
}

fn need(stack: &[Value], length: usize) -> Result<()> {
    if stack.len() < length {
        Err(ScriptError::Rule("INVALID_STACK_OPERATION"))
    } else {
        Ok(())
    }
}

pub(crate) fn pop(stack: &mut Vec<Value>) -> Result<Value> {
    stack
        .pop()
        .ok_or(ScriptError::Rule("INVALID_STACK_OPERATION"))
}

pub(crate) fn top(stack: &[Value]) -> Result<&Value> {
    stack
        .last()
        .ok_or(ScriptError::Rule("INVALID_STACK_OPERATION"))
}
