const express = require("express");
import * as lodash from "lodash";

async function loadUsers(ids) {
  const out = [];
  for (const id of ids) {
    const res = await fetch(`/api/users/${id}`);
    out.push(res);
  }
  return out;
}

module.exports = { loadUsers, lodash, express };
